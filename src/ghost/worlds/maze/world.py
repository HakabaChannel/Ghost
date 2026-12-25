"""Fourth knowledge universe: 2D Grid Geodesic ``MazeWorld`` (R-2).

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
from ghost.worlds.maze.renderer import (
    render_image_view,
    render_sequence_view,
    render_symbolic_view,
)
from ghost.worlds.maze.topology import (
    MazeParams,
    MazeTopology,
    build_distance_knn,
    build_maze_topology,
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


class MazeWorld(BaseWorld):
    """Non-Euclidean geodesic grid-maze World with controllable loop topology (``braid_ratio``).

    Provides three heterogeneous, non-leaking observation views per anchor cell:
    - ``"symbolic"`` (``modality="numeric"``): ``(N, 4 * n_fourier_freqs + 36)`` ``float32``
    - ``"image"`` (``modality="image"``): ``(N, 5, G, G)`` ``float32``
    - ``"sequence"`` (``modality="sequence"``): ``(N, walk_length, 10)`` ``float32``

    Targets:
    - ``"landmark_distances"``: ``(N, n_landmarks)`` ``float32`` normalized BFS shortest-path
      distances in ``[0, 1]`` to deterministic farthest-point landmarks.
    """

    def __init__(
        self,
        params: MazeParams | None = None,
        *,
        world_id: str | None = None,
    ) -> None:
        if params is None:
            resolved_params = MazeParams()
        elif isinstance(params, MazeParams):
            resolved_params = params
        else:
            raise ValueError("params must be a MazeParams instance or None.")

        if world_id is None:
            resolved_id = (
                f"maze_g{resolved_params.grid_size}"
                f"_b{resolved_params.braid_ratio:.2f}"
                f"_s{resolved_params.maze_seed}_v1"
            )
        else:
            if not isinstance(world_id, str) or not world_id.strip():
                raise ValueError("world_id must be a non-empty string or None.")
            resolved_id = world_id

        self._params = resolved_params
        self._world_id = resolved_id
        self._topology: MazeTopology = build_maze_topology(resolved_params)

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def params(self) -> MazeParams:
        return self._params

    @property
    def topology(self) -> MazeTopology:
        return self._topology

    @property
    def n_total_cells(self) -> int:
        return self._params.n_total_cells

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
            raise ValueError(f"MazeWorld requires integer anchor_ids (got {ids.dtype}).")
        if bool(np.any(ids < 0)) or bool(np.any(ids >= self.n_total_cells)):
            raise ValueError(
                f"MazeWorld anchor_ids must be in [0, {self.n_total_cells})."
            )
        return ids.astype(np.int64, copy=False)

    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` unique cell IDs in strict ascending ``int64`` order."""
        n_val = _validate_int_range(n, "n", min_value=1, max_value=self.n_total_cells)
        seed_val = _validate_seed(seed)

        rng = np.random.default_rng(seed_val)
        chosen = rng.choice(self.n_total_cells, size=n_val, replace=False)
        anchor_ids = np.sort(chosen).astype(np.int64, copy=False)

        return AnchorSet(
            world_id=self._world_id,
            anchor_ids=anchor_ids,
            metadata={
                "grid_size": self._params.grid_size,
                "braid_ratio": self._params.braid_ratio,
                "maze_seed": self._params.maze_seed,
                "seed": seed_val,
                "split": "sample",
            },
        )

    def sample_disjoint_splits(
        self,
        split_sizes: Mapping[str, int],
        seed: int,
    ) -> dict[str, AnchorSet]:
        """Deterministically partition cells into strictly disjoint named ``AnchorSet`` splits."""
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

        if total_requested > self.n_total_cells:
            raise ValueError(
                f"Sum of split_sizes ({total_requested}) exceeds total maze cells ({self.n_total_cells})."
            )

        rng = np.random.default_rng(seed_val)
        perm = rng.permutation(self.n_total_cells).astype(np.int64, copy=False)

        splits: dict[str, AnchorSet] = {}
        cursor = 0
        for name, sz in validated:
            ids = np.sort(perm[cursor : cursor + sz]).astype(np.int64, copy=False)
            cursor += sz
            splits[name] = AnchorSet(
                world_id=self._world_id,
                anchor_ids=ids,
                metadata={
                    "grid_size": self._params.grid_size,
                    "braid_ratio": self._params.braid_ratio,
                    "maze_seed": self._params.maze_seed,
                    "seed": seed_val,
                    "split": name,
                },
            )

        assert_disjoint_anchor_sets(splits)
        return splits

    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render non-leaking ``symbolic``, ``image``, and ``sequence`` views aligned to ``anchors``."""
        ids = self._validate_anchors(anchors)
        return {
            "symbolic": ObservationView(
                view_name="symbolic",
                modality="numeric",
                anchor_ids=anchors.anchor_ids,
                data=render_symbolic_view(self._topology, ids),
            ),
            "image": ObservationView(
                view_name="image",
                modality="image",
                anchor_ids=anchors.anchor_ids,
                data=render_image_view(self._topology, ids),
            ),
            "sequence": ObservationView(
                view_name="sequence",
                modality="sequence",
                anchor_ids=anchors.anchor_ids,
                data=render_sequence_view(self._topology, ids),
            ),
        }

    def render_targets(self, anchors: AnchorSet) -> dict[str, np.ndarray]:
        """Return normalized BFS geodesic landmark distance targets ``(N, L)`` ``float32``."""
        ids = self._validate_anchors(anchors)
        lm = np.array(self._topology.landmark_distances[ids], dtype=np.float32, copy=True)
        return {"landmark_distances": lm}

    def _euclidean_distance_matrix(self, ids: np.ndarray) -> np.ndarray:
        g = self._params.grid_size
        rows = (ids // g).astype(np.float64)
        cols = (ids % g).astype(np.float64)
        dr = rows[:, None] - rows[None, :]
        dc = cols[:, None] - cols[None, :]
        return np.sqrt(dr * dr + dc * dc)

    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the geodesic shortest-path k-NN ``LocalChart`` over ``anchors``."""
        ids = self._validate_anchors(anchors)
        geo_dist = self._topology.dist_matrix[np.ix_(ids, ids)].astype(np.float64)
        euc_dist = self._euclidean_distance_matrix(ids)
        neighbors, weights = build_distance_knn(geo_dist, euc_dist, k=k)
        return LocalChart(
            source_id=self._world_id,
            layer_name="ground_truth_maze_geodesic",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )

    def euclidean_baseline_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the wall-ignoring 2D grid Euclidean k-NN ``LocalChart`` for divergence audits."""
        ids = self._validate_anchors(anchors)
        euc_dist = self._euclidean_distance_matrix(ids)
        neighbors, weights = build_distance_knn(euc_dist, None, k=k)
        return LocalChart(
            source_id=self._world_id,
            layer_name="baseline_euclidean_2d",
            anchor_ids=anchors.anchor_ids,
            k=int(k),
            neighbors=neighbors,
            weights=weights,
        )
