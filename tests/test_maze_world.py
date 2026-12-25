"""Contract, geometry, non-leakage, and AST isolation tests for MazeWorld (R-2)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from ghost.core import assert_disjoint_anchor_sets as core_assert_disjoint
from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import AnchorSet, LocalChart
from ghost.core.types import assert_disjoint_anchor_sets as types_assert_disjoint
from ghost.genesis import assert_disjoint_anchor_sets as genesis_assert_disjoint
from ghost.genesis.canonical_corpus import (
    assert_disjoint_anchor_sets as corpus_assert_disjoint,
)
from ghost.worlds.maze import MazeParams, MazeWorld
from ghost.worlds.maze.topology import DIR_DELTAS

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _has_bare_assert(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


# ---------------------------------------------------------------------------
# 1. Layer isolation & assert_disjoint_anchor_sets promotion tests
# ---------------------------------------------------------------------------


def test_core_types_inv1_and_disjoint_promotion() -> None:
    # Exact same function object across all export paths.
    assert types_assert_disjoint is core_assert_disjoint
    assert types_assert_disjoint is corpus_assert_disjoint
    assert types_assert_disjoint is genesis_assert_disjoint

    # INV-1: src/ghost/core/types.py must never import forbidden packages.
    types_path = _REPO_ROOT / "src" / "ghost" / "core" / "types.py"
    imports = _collect_imported_modules(types_path)
    forbidden_prefixes = ("torch", "scipy", "pickle", "ghost.worlds", "ghost.bodies", "ghost.genesis", "ghost.eval", "ghost.viz")
    for mod in imports:
        for prefix in forbidden_prefixes:
            assert not (mod == prefix or mod.startswith(prefix + ".")), (
                f"INV-1 violation in core/types.py: forbidden import {mod!r}"
            )

    # Disjoint validation raises ValueError on overlap and world_id mismatch.
    a1 = AnchorSet(world_id="w1", anchor_ids=np.array([0, 2, 4], dtype=np.int64))
    a2 = AnchorSet(world_id="w1", anchor_ids=np.array([1, 3, 5], dtype=np.int64))
    a_overlap = AnchorSet(world_id="w1", anchor_ids=np.array([4, 6], dtype=np.int64))
    a_other_world = AnchorSet(world_id="w2", anchor_ids=np.array([7, 8], dtype=np.int64))

    types_assert_disjoint({"s1": a1, "s2": a2})
    with pytest.raises(ValueError, match="overlap"):
        types_assert_disjoint({"s1": a1, "s2": a_overlap})
    with pytest.raises(ValueError, match="world_id mismatch"):
        types_assert_disjoint({"s1": a1, "s2": a_other_world})


def test_maze_modules_ast_isolation_and_no_bare_assert() -> None:
    maze_dir = _REPO_ROOT / "src" / "ghost" / "worlds" / "maze"
    py_files = sorted(maze_dir.glob("*.py"))
    assert len(py_files) == 4

    forbidden_prefixes = ("torch", "scipy", "pickle", "ghost.genesis", "ghost.bodies", "ghost.viz")
    for py_file in py_files:
        assert not _has_bare_assert(py_file), f"Bare assert found in {py_file.name}"
        imports = _collect_imported_modules(py_file)
        for mod in imports:
            for prefix in forbidden_prefixes:
                assert not (mod == prefix or mod.startswith(prefix + ".")), (
                    f"Forbidden import {mod!r} in {py_file.name}"
                )


# ---------------------------------------------------------------------------
# 2. Topology & phase-transition axis tests
# ---------------------------------------------------------------------------


def test_spanning_tree_exact_betti_zero_and_connectivity() -> None:
    world = MazeWorld(MazeParams(grid_size=16, braid_ratio=0.0, maze_seed=7))
    topo = world.topology

    assert topo.n_connected_components == 1
    assert topo.n_undirected_edges == 16 * 16 - 1
    assert topo.betti_1 == 0
    assert topo.diameter >= 16
    assert topo.dead_end_ratio > 0.1
    assert topo.mean_detour_ratio > 1.3
    assert topo.landmarks.shape == (8,)
    assert np.unique(topo.landmarks).shape[0] == 8
    assert topo.landmark_distances.shape == (256, 8)
    assert topo.landmark_distances.dtype == np.float32
    assert float(np.min(topo.landmark_distances)) >= 0.0
    assert float(np.max(topo.landmark_distances)) <= 1.0 + 1e-6


def test_braid_ratio_monotonically_increases_betti_1() -> None:
    ratios = (0.0, 0.15, 0.50, 1.0)
    bettis = []
    detours = []
    for br in ratios:
        w = MazeWorld(MazeParams(grid_size=12, braid_ratio=br, maze_seed=42))
        assert w.topology.n_connected_components == 1
        bettis.append(w.topology.betti_1)
        detours.append(w.topology.mean_detour_ratio)

    assert bettis[0] == 0
    for i in range(len(bettis) - 1):
        assert bettis[i] < bettis[i + 1], f"betti_1 did not strictly increase: {bettis}"
    # Full open grid (braid_ratio=1.0) has exact Manhattan geodesics -> detour ratio == 1.0.
    assert np.isclose(detours[-1], 1.0, atol=1e-9)
    assert detours[0] > detours[1] > detours[2] > detours[3]


# ---------------------------------------------------------------------------
# 3. Three modalities: shapes, determinism, non-leakage, walk validity
# ---------------------------------------------------------------------------


def test_render_views_shapes_determinism_and_non_leakage() -> None:
    w1 = MazeWorld(MazeParams(grid_size=12, braid_ratio=0.0, maze_seed=11, n_landmarks=4, walk_length=12, n_fourier_freqs=6))
    w2 = MazeWorld(MazeParams(grid_size=12, braid_ratio=0.0, maze_seed=11, n_landmarks=12, walk_length=12, n_fourier_freqs=6))

    a1 = w1.sample_anchors(32, seed=5)
    a2 = AnchorSet(world_id=w2.world_id, anchor_ids=a1.anchor_ids)

    v1 = w1.render_views(a1)
    v1_repeat = w1.render_views(a1)
    v2 = w2.render_views(a2)

    assert set(v1.keys()) == {"symbolic", "image", "sequence"}
    assert v1["symbolic"].modality == "numeric"
    assert v1["image"].modality == "image"
    assert v1["sequence"].modality == "sequence"

    assert v1["symbolic"].data.shape == (32, 4 * 6 + 36)
    assert v1["image"].data.shape == (32, 5, 12, 12)
    assert v1["sequence"].data.shape == (32, 12, 10)

    for key in ("symbolic", "image", "sequence"):
        arr1 = v1[key].data
        assert arr1.dtype == np.float32
        assert bool(np.all(np.isfinite(arr1)))
        # Strict determinism.
        assert np.array_equal(arr1, v1_repeat[key].data)
        # Non-leakage: changing n_landmarks must NOT alter any rendered view by 1 bit.
        assert np.array_equal(arr1, v2[key].data)

    # Image channel 4 Gaussian peak == 1.0 at each cell's (r, c).
    img = v1["image"].data
    for idx, cid in enumerate(a1.anchor_ids):
        r, c = divmod(int(cid), 12)
        assert np.isclose(img[idx, 4, r, c], 1.0, atol=1e-6)

    # Sequence walk strictly obeys maze walls and t=0 has zero move vector.
    seq = v1["sequence"].data
    passable = w1.topology.passable
    assert np.all(seq[:, 0, 6:10] == 0.0)
    for idx, cid in enumerate(a1.anchor_ids):
        r0, c0 = divmod(int(cid), 12)
        assert np.isclose(seq[idx, 0, 0], r0 / 11.0, atol=1e-6)
        assert np.isclose(seq[idx, 0, 1], c0 / 11.0, atol=1e-6)
        cur_r, cur_c = r0, c0
        for t in range(1, 12):
            move = seq[idx, t, 6:10]
            assert np.isclose(np.sum(move), 1.0, atol=1e-6)
            d = int(np.argmax(move))
            assert bool(passable[cur_r, cur_c, d]), "Walk crossed a closed wall!"
            dr, dc = DIR_DELTAS[d]
            cur_r += dr
            cur_c += dc
            assert np.isclose(seq[idx, t, 0], cur_r / 11.0, atol=1e-6)
            assert np.isclose(seq[idx, t, 1], cur_c / 11.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Ground-truth chart (INV-3), Euclidean divergence, and disjoint splits
# ---------------------------------------------------------------------------


def test_ground_truth_chart_and_euclidean_divergence() -> None:
    world = MazeWorld(MazeParams(grid_size=16, braid_ratio=0.0, maze_seed=42))
    anchors = world.sample_anchors(64, seed=10)

    gt_chart = world.ground_truth_chart(anchors, k=8)
    euc_chart = world.euclidean_baseline_chart(anchors, k=8)

    assert isinstance(gt_chart, LocalChart)
    assert gt_chart.layer_name == "ground_truth_maze_geodesic"
    assert euc_chart.layer_name == "baseline_euclidean_2d"
    assert bool(np.all(gt_chart.weights > 0.0))
    assert bool(np.all(np.isfinite(gt_chart.weights)))

    # Walls must cause geodesic k-NN to diverge meaningfully from 2D Euclidean k-NN.
    gt_mask = chart_to_adjacency_mask(gt_chart, min_weight=0.0)
    euc_mask = chart_to_adjacency_mask(euc_chart, min_weight=0.0)
    overlap = float(np.count_nonzero(gt_mask & euc_mask)) / float(np.count_nonzero(gt_mask))
    assert overlap < 0.75, f"Expected geodesic/Euclidean divergence on spanning-tree maze, got overlap={overlap:.3f}"


def test_sample_disjoint_splits_zero_overlap_and_validation() -> None:
    world = MazeWorld(MazeParams(grid_size=32, braid_ratio=0.0, maze_seed=42))
    splits = world.sample_disjoint_splits(
        {"train": 524, "probe_train": 180, "eval": 160, "ghost": 160},
        seed=99,
    )
    assert sum(s.n_anchors for s in splits.values()) == 1024
    types_assert_disjoint(splits)

    # Determinism check.
    splits2 = world.sample_disjoint_splits(
        {"train": 524, "probe_train": 180, "eval": 160, "ghost": 160},
        seed=99,
    )
    for key in splits:
        assert np.array_equal(splits[key].anchor_ids, splits2[key].anchor_ids)

    # Oversized split sum raises ValueError.
    with pytest.raises(ValueError, match="exceeds total maze cells"):
        world.sample_disjoint_splits({"a": 600, "b": 500}, seed=0)


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        MazeParams(grid_size=5)
    with pytest.raises(ValueError):
        MazeParams(braid_ratio=-0.1)
    with pytest.raises(ValueError):
        MazeParams(braid_ratio=1.1)
    with pytest.raises(ValueError):
        MazeParams(n_landmarks=1)
    with pytest.raises(ValueError):
        MazeParams(grid_size=6, n_landmarks=37)
    with pytest.raises(ValueError):
        MazeParams(walk_length=1)
    with pytest.raises(ValueError):
        MazeParams(n_fourier_freqs=0)
    with pytest.raises(ValueError):
        MazeParams(grid_size=True)  # type: ignore[arg-type]

    world = MazeWorld(MazeParams(grid_size=8))
    with pytest.raises(ValueError):
        world.sample_anchors(0, seed=0)
    with pytest.raises(ValueError):
        world.sample_anchors(65, seed=0)
    wrong_world = AnchorSet(world_id="other_world", anchor_ids=np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="world_id mismatch"):
        world.render_views(wrong_world)
