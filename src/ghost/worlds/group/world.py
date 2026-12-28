"""Sixth knowledge universe: Finite Group Word Problem ``FiniteGroupWorld`` (R-2 / W6).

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
from ghost.worlds.group.algebra import (
    PAD_TOKEN,
    FiniteGroupParams,
    FiniteGroupPool,
    build_distance_knn,
    build_group_pool,
)
from ghost.worlds.group.renderer import (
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


def _build_default_world_id(params: FiniteGroupParams) -> str:
    fam = params.group_family
    step_tag = f"_m{params.extra_rot_step}" if params.extra_rot_step is not None else ""
    if fam in ("dihedral", "dihedral_abelian_prism"):
        return f"group_{fam}_n{params.order_n}{step_tag}_s{params.world_seed}_v1"
    if fam == "cyclic":
        return f"group_cyclic_m{params.order_n}{step_tag}_s{params.world_seed}_v1"
    if fam == "symmetric_s4_cyclic":
        return f"group_s4_z{params.cyclic_order}_s{params.world_seed}_v1"
    return f"group_{fam}_s{params.world_seed}_v1"


class FiniteGroupWorld(BaseWorld):
    """Finite group word-problem world (non-abelian groups + matched abelian controls).

    Provides three heterogeneous, purely syntactic, non-leaking observation views:
    - ``"tokens"`` (``modality="tokens"``): ``(N, seq_len)`` ``int64``
    - ``"onehot_seq"`` (``modality="sequence"``): ``(N, seq_len, max_vocab)`` ``float32``
    - ``"pair_grid"`` (``modality="image"``): ``(N, max_vocab + 3, seq_len, seq_len)`` ``float32``

    Also provides:
    - ``render_flat_onehot_view(anchors)``: ``(N, seq_len * max_vocab)`` ``float32``
    - ``render_targets(anchors)``: ``{"group_element": int64[N], ...}``
    - ``render_transitions(anchors)``: pure-NumPy state-action transition dictionary
      compatible with ``build_action_typed_transition_sheaf``.
    """

    def __init__(
        self,
        params: FiniteGroupParams | None = None,
        *,
        world_id: str | None = None,
    ) -> None:
        if params is None:
            resolved_params = FiniteGroupParams()
        elif isinstance(params, FiniteGroupParams):
            resolved_params = params
        else:
            raise ValueError("params must be a FiniteGroupParams instance or None.")

        if world_id is None:
            resolved_id = _build_default_world_id(resolved_params)
        else:
            if not isinstance(world_id, str) or not world_id.strip():
                raise ValueError("world_id must be a non-empty string or None.")
            resolved_id = world_id

        self._params = resolved_params
        self._world_id = resolved_id
        self._pool: FiniteGroupPool = build_group_pool(resolved_params)

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def params(self) -> FiniteGroupParams:
        return self._params

    @property
    def pool_size(self) -> int:
        return self._params.pool_size

    @property
    def n_total_states(self) -> int:
        return self._params.n_total_states

    @property
    def n_generators(self) -> int:
        return self._params.n_generators

    @property
    def action_labels(self) -> tuple[str, ...]:
        return self._pool.action_labels

    @property
    def diameter(self) -> int:
        return self._pool.diameter

    @property
    def n_ghost_reserve(self) -> int:
        return int(self._pool.ghost_reserve_ids.shape[0])

    @property
    def min_transition_cover_size(self) -> int:
        """Minimum ``ghost_pool`` size guaranteeing 100% ``(state, generator)`` coverage."""
        return int(self._pool.transition_cover_ids.shape[0])

    @property
    def mul_table(self) -> np.ndarray:
        """Read-only Cayley right-multiplication table ``(n_states, n_generators)``."""
        return self._pool.mul_table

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
            raise ValueError(
                f"FiniteGroupWorld requires integer anchor_ids (got {ids.dtype})."
            )
        if bool(np.any(ids < 0)) or bool(np.any(ids >= self.pool_size)):
            raise ValueError(
                f"FiniteGroupWorld anchor_ids must be in [0, {self.pool_size})."
            )
        return ids.astype(np.int64, copy=False)

    def get_tokens(self, anchors: AnchorSet) -> np.ndarray:
        """Return raw token array ``(N, seq_len)`` ``int64`` aligned to ``anchors``."""
        ids = self._validate_anchors(anchors)
        return np.array(self._pool.tokens[ids], dtype=np.int64, copy=True)

    def get_state_indices(self, anchors: AnchorSet) -> np.ndarray:
        """Return final group element state indices ``(N,)`` ``int64`` aligned to ``anchors``."""
        ids = self._validate_anchors(anchors)
        return np.array(self._pool.state_indices[ids], dtype=np.int64, copy=True)

    def get_state_distance_matrix(self, anchors: AnchorSet) -> np.ndarray:
        """Return exact Cayley shortest-path distance matrix ``(N, N)`` ``int32`` on ``anchors``."""
        ids = self._validate_anchors(anchors)
        s_idx = self._pool.state_indices[ids]
        return np.array(self._pool.dist_matrix[np.ix_(s_idx, s_idx)], dtype=np.int32, copy=True)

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
                "group_family": self._params.group_family,
                "order_n": self._params.order_n,
                "n_total_states": self.n_total_states,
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
        """Partition anchors into strictly disjoint named splits with 0.0% word overlap.

        If ``"ghost"`` (or ``"ghost_pool"``) is requested with size ``<= n_ghost_reserve``,
        assigns a prefix of the pre-reserved connected unique-state ghost set.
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
        cover_ids = self._pool.transition_cover_ids
        assigned: dict[str, np.ndarray] = {}
        used_mask = np.zeros(self.pool_size, dtype=bool)
        split_names = {name for name, _ in validated}

        if (
            self._params.ensure_transition_cover
            and "ghost_pool" in split_names
            and "ghost" not in split_names
        ):
            gp_size = dict(validated)["ghost_pool"]
            min_cover = int(cover_ids.shape[0])
            if gp_size < min_cover:
                raise ValueError(
                    f"split_sizes['ghost_pool'] ({gp_size}) must be >= "
                    f"min_transition_cover_size ({min_cover}) when ensure_transition_cover=True."
                )
            used_mask[cover_ids] = True
            extra_needed = gp_size - min_cover
            if extra_needed > 0:
                avail = np.flatnonzero(~used_mask).astype(np.int64, copy=False)
                extra_pick = avail[rng.permutation(avail.shape[0])[:extra_needed]]
                used_mask[extra_pick] = True
                ghost_pool_ids = np.sort(np.concatenate([cover_ids, extra_pick])).astype(
                    np.int64, copy=False
                )
            else:
                ghost_pool_ids = np.sort(cover_ids).astype(np.int64, copy=False)
            assigned["ghost_pool"] = ghost_pool_ids
        else:
            for name, sz in validated:
                if name in ("ghost", "ghost_pool"):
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
                    "group_family": self._params.group_family,
                    "order_n": self._params.order_n,
                    "n_total_states": self.n_total_states,
                    "world_seed": self._params.world_seed,
                    "seed": seed_val,
                    "split": name,
                },
            )

        assert_disjoint_anchor_sets(splits)
        seen_toks: set[tuple[int, ...]] = set()
        for name, aset in splits.items():
            toks = self._pool.tokens[aset.anchor_ids]
            for row in toks:
                key = tuple(int(v) for v in row)
                if key in seen_toks:
                    raise RuntimeError(f"Word sequence overlap detected involving split {name!r}.")
                seen_toks.add(key)

        return splits

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render non-leaking ``tokens``, ``onehot_seq``, and ``pair_grid`` views."""
        ids = self._validate_anchors(anchors)
        raw_tokens = self._pool.tokens[ids]
        mv = self._params.max_vocab
        return {
            "tokens": ObservationView(
                view_name="tokens",
                modality="tokens",
                anchor_ids=anchors.anchor_ids,
                data=render_tokens_view(raw_tokens, max_vocab=mv),
            ),
            "onehot_seq": ObservationView(
                view_name="onehot_seq",
                modality="sequence",
                anchor_ids=anchors.anchor_ids,
                data=render_onehot_seq_view(raw_tokens, max_vocab=mv),
            ),
            "pair_grid": ObservationView(
                view_name="pair_grid",
                modality="image",
                anchor_ids=anchors.anchor_ids,
                data=render_pair_grid_view(raw_tokens, max_vocab=mv),
            ),
        }

    def render_flat_onehot_view(self, anchors: AnchorSet) -> ObservationView:
        """Render explicit flattened one-hot view ``(N, seq_len * max_vocab)``."""
        ids = self._validate_anchors(anchors)
        raw_tokens = self._pool.tokens[ids]
        return ObservationView(
            view_name="flat_onehot",
            modality="numeric",
            anchor_ids=anchors.anchor_ids,
            data=render_flat_onehot_view(raw_tokens, max_vocab=self._params.max_vocab),
        )

    def render_targets(self, anchors: AnchorSet) -> dict[str, np.ndarray]:
        """Return target dictionary ``{"group_element": int64[N], ...}``."""
        ids = self._validate_anchors(anchors)
        out: dict[str, np.ndarray] = {
            "group_element": np.array(self._pool.state_indices[ids], dtype=np.int64, copy=True),
        }
        if self._params.group_family in ("dihedral", "dihedral_abelian_prism"):
            out["rot_k"] = np.array(self._pool.rot_k[ids], dtype=np.int64, copy=True)
            out["flip_f"] = np.array(self._pool.flip_f[ids], dtype=np.int64, copy=True)
        return out

    def render_transitions(self, anchors: AnchorSet) -> dict[str, Any]:
        """Extract exact right-multiplication transitions from ``anchors`` word rollouts.

        Returns a pure-NumPy dictionary compatible with ``build_action_typed_transition_sheaf``:
        - ``"state_t"``: ``int64[T]``
        - ``"action"``: ``int64[T]`` (0-indexed generator ID)
        - ``"state_next"``: ``int64[T]``
        - ``"anchor_id"``: ``int64[T]``
        - ``"step"``: ``int64[T]``
        - ``"action_labels"``: ``tuple[str, ...]``
        - ``"n_states"``: ``int``
        - ``"unique_transitions"``: ``int64[E, 3]`` sorted unique ``(state_t, action, state_next)``
        """
        ids = self._validate_anchors(anchors)
        toks = self._pool.tokens[ids]
        mul_table = self._pool.mul_table

        state_t_list: list[int] = []
        action_list: list[int] = []
        state_next_list: list[int] = []
        anchor_id_list: list[int] = []
        step_list: list[int] = []
        uniq_set: set[tuple[int, int, int]] = set()

        for row_idx in range(ids.shape[0]):
            aid = int(ids[row_idx])
            cur = 0  # Identity element e
            step_idx = 0
            for raw_tok in toks[row_idx]:
                tok = int(raw_tok)
                if tok == PAD_TOKEN:
                    continue
                act = tok - 1
                nxt = int(mul_table[cur, act])
                state_t_list.append(cur)
                action_list.append(act)
                state_next_list.append(nxt)
                anchor_id_list.append(aid)
                step_list.append(step_idx)
                uniq_set.add((cur, act, nxt))
                cur = nxt
                step_idx += 1

        if uniq_set:
            unique_transitions = np.asarray(sorted(uniq_set), dtype=np.int64)
        else:
            unique_transitions = np.empty((0, 3), dtype=np.int64)

        return {
            "state_t": np.asarray(state_t_list, dtype=np.int64),
            "action": np.asarray(action_list, dtype=np.int64),
            "state_next": np.asarray(state_next_list, dtype=np.int64),
            "anchor_id": np.asarray(anchor_id_list, dtype=np.int64),
            "step": np.asarray(step_list, dtype=np.int64),
            "action_labels": self._pool.action_labels,
            "n_states": self.n_total_states,
            "unique_transitions": unique_transitions,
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
        toks = self._pool.tokens[ids]
        return np.sum(toks[:, None, :] != toks[None, :, :], axis=2).astype(np.int32)

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the exact Cayley shortest-path k-NN ``LocalChart`` over ``anchors``."""
        ids = self._validate_anchors(anchors)
        state_idxs = self._pool.state_indices[ids]
        dist_mat = self._pool.dist_matrix[np.ix_(state_idxs, state_idxs)].astype(np.float64)
        tiebreak = state_idxs.astype(np.float64)[None, :]
        tiebreak = np.broadcast_to(tiebreak, dist_mat.shape).copy()
        neighbors, weights = build_distance_knn(dist_mat, tiebreak, k=k)
        return LocalChart(
            source_id=self._world_id,
            layer_name=f"ground_truth_{self._params.group_family}",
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
