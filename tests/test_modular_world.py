"""Contract, invariant, geometry, and core-integration tests for ModularArithWorld (M8A-1)."""

from __future__ import annotations

import ast
import json
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from ghost.core import (
    AnchorSet,
    assert_anchor_alignment,
    calibrate_pair,
    extract_consensus_ghost,
)
from ghost.worlds import BaseWorld, ModularArithWorld
from ghost.worlds.modular import (
    binary_bit_width,
    compute_modular_target,
    cyclic_distance_1d,
    decode_binary_view,
    decode_pair_ids,
    encode_pair_ids,
    is_prime,
    render_binary_view,
    target_circle_distance_matrix,
    torus_distance_matrix,
)

FORBIDDEN_IMPORTS = frozenset({"torch", "jax", "tensorflow", "sklearn", "scipy"})


def _count_undirected_components(neighbors: np.ndarray) -> int:
    """Count connected components of the undirected graph induced by k-NN neighbors."""
    n = int(neighbors.shape[0])
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in neighbors[i]:
            j_int = int(j)
            adj[i].add(j_int)
            adj[j_int].add(i)

    visited = [False] * n
    components = 0
    for start in range(n):
        if visited[start]:
            continue
        components += 1
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
    return components


def test_modular_world_ast_dependency_isolation() -> None:
    """R8A1-4 (1): Modular world modules must not import ML/SciPy frameworks."""
    modular_dir = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "ghost"
        / "worlds"
        / "modular"
    )
    py_files = sorted(modular_dir.glob("*.py"))
    assert len(py_files) >= 4, f"Expected modular package files under {modular_dir}"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, (
                        f"Forbidden import {alias.name!r} found in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, (
                    f"Forbidden import-from {node.module!r} found in {py_file.name}"
                )


def test_validation_and_fail_fast() -> None:
    """R8A1-4 (2): Fail-fast validation on prime modulus, operation, counts, splits, and k."""
    assert issubclass(ModularArithWorld, BaseWorld)
    assert is_prime(5) is True
    assert is_prime(59) is True
    for non_prime in (-7, 0, 1, 4, 9, 15, True, False):
        assert is_prime(non_prime) is False  # type: ignore[arg-type]

    # Invalid prime moduli: non-primes, p < 5, and booleans.
    for bad_p in (4, 9, 15, 1, 0, -7, 2, 3, True, False):
        with pytest.raises(ValueError):
            ModularArithWorld(p=bad_p)  # type: ignore[arg-type]

    # Unknown operation.
    with pytest.raises(ValueError):
        ModularArithWorld(p=7, operation="sub")
    with pytest.raises(ValueError):
        compute_modular_target(np.array([1]), np.array([2]), p=7, operation="sub")

    world = ModularArithWorld(p=7, operation="add")
    assert world.world_id == "modular_add_p7_v1"
    assert world.p == 7
    assert world.operation == "add"
    assert world.n_total_pairs == 49
    assert world.bit_width == 3

    # sample_anchors range and bool checks.
    for bad_n in (0, -1, 50, True, False):
        with pytest.raises(ValueError):
            world.sample_anchors(n=bad_n, seed=0)  # type: ignore[arg-type]

    # sample_split_anchors range, bool, and empty-side checks.
    for bad_frac in (0.0, -0.1, 1.0, 1.2, float("nan"), True, 1e-9, 1.0 - 1e-9):
        with pytest.raises(ValueError):
            world.sample_split_anchors(train_fraction=bad_frac, seed=0)  # type: ignore[arg-type]

    anchors = world.sample_anchors(n=10, seed=0)
    # Metadata must be JSON-serializable.
    json.dumps(dict(anchors.metadata), allow_nan=False)

    # subsample_anchors range and bool checks.
    for bad_sub in (0, -5, 11, True, False):
        with pytest.raises(ValueError):
            world.subsample_anchors(anchors, n=bad_sub, seed=0)  # type: ignore[arg-type]

    # Mismatched world_id AnchorSet rejected across all consumer methods.
    foreign_anchors = AnchorSet(
        world_id="modular_mul_p7_v1",
        anchor_ids=anchors.anchor_ids,
        metadata={"p": 7, "operation": "mul"},
    )
    with pytest.raises(ValueError):
        world.subsample_anchors(foreign_anchors, n=5, seed=0)
    with pytest.raises(ValueError):
        world.targets_for_anchors(foreign_anchors)
    with pytest.raises(ValueError):
        world.render_views(foreign_anchors)
    with pytest.raises(ValueError):
        world.ground_truth_chart(foreign_anchors, k=3)
    with pytest.raises(ValueError):
        world.torus_ground_truth_chart(foreign_anchors, k=3)

    # Invalid k values for both charts.
    for bad_k in (0, -2, 10, 15, True, False):
        with pytest.raises(ValueError):
            world.ground_truth_chart(anchors, k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            world.torus_ground_truth_chart(anchors, k=bad_k)  # type: ignore[arg-type]


def test_determinism_split_and_subsample() -> None:
    """R8A1-4 (3): Deterministic sampling, disjoint exhaustive split, and non-leaking subsample."""
    world = ModularArithWorld(p=59, operation="add")
    assert world.world_id == "modular_add_p59_v1"

    # Full pair ID encoding/decoding round-trip over all p^2 pairs.
    all_ids = np.arange(world.n_total_pairs, dtype=np.int64)
    a_all, b_all = decode_pair_ids(all_ids, world.p)
    assert np.array_equal(encode_pair_ids(a_all, b_all, world.p), all_ids)
    assert np.array_equal(a_all, all_ids // world.p)
    assert np.array_equal(b_all, all_ids % world.p)

    # sample_anchors determinism.
    s1 = world.sample_anchors(n=100, seed=42)
    s2 = world.sample_anchors(n=100, seed=42)
    s3 = world.sample_anchors(n=100, seed=43)
    assert np.array_equal(s1.anchor_ids, s2.anchor_ids)
    assert not np.array_equal(s1.anchor_ids, s3.anchor_ids)
    assert s1.metadata["split"] == "sample"

    # sample_split_anchors determinism, disjointness, exhaustiveness, strict ordering.
    train_a, val_a = world.sample_split_anchors(train_fraction=0.4, seed=42)
    train_b, val_b = world.sample_split_anchors(train_fraction=0.4, seed=42)
    train_c, _ = world.sample_split_anchors(train_fraction=0.4, seed=99)

    assert np.array_equal(train_a.anchor_ids, train_b.anchor_ids)
    assert np.array_equal(val_a.anchor_ids, val_b.anchor_ids)
    assert not np.array_equal(train_a.anchor_ids, train_c.anchor_ids)

    assert bool(np.all(train_a.anchor_ids[:-1] < train_a.anchor_ids[1:]))
    assert bool(np.all(val_a.anchor_ids[:-1] < val_a.anchor_ids[1:]))

    train_set = set(train_a.anchor_ids.tolist())
    val_set = set(val_a.anchor_ids.tolist())
    assert train_set.isdisjoint(val_set)
    assert train_set | val_set == set(range(world.n_total_pairs))
    assert train_a.n_anchors == 1392
    assert val_a.n_anchors == 2089

    # subsample_anchors from val must stay strictly inside val and disjoint from train.
    sub_a = world.subsample_anchors(val_a, n=240, seed=42)
    sub_b = world.subsample_anchors(val_a, n=240, seed=42)
    sub_c = world.subsample_anchors(val_a, n=240, seed=7)

    assert np.array_equal(sub_a.anchor_ids, sub_b.anchor_ids)
    assert not np.array_equal(sub_a.anchor_ids, sub_c.anchor_ids)
    assert sub_a.n_anchors == 240
    assert bool(np.all(sub_a.anchor_ids[:-1] < sub_a.anchor_ids[1:]))
    assert sub_a.metadata["split"] == "subsample"
    json.dumps(dict(sub_a.metadata), allow_nan=False)

    sub_set = set(sub_a.anchor_ids.tolist())
    assert sub_set.issubset(val_set)
    assert sub_set.isdisjoint(train_set)


def test_three_modality_views_and_zero_leakage() -> None:
    """R8A1-4 (4): 3-modality shapes/dtypes/freeze, binary round-trip, and zero target leakage."""
    p = 11
    world_add = ModularArithWorld(p=p, operation="add")
    world_mul = ModularArithWorld(p=p, operation="mul")
    assert world_mul.world_id == "modular_mul_p11_v1"

    all_ids = np.arange(p * p, dtype=np.int64)
    anchors_add = AnchorSet(world_id=world_add.world_id, anchor_ids=all_ids)
    anchors_mul = AnchorSet(world_id=world_mul.world_id, anchor_ids=all_ids)

    views_add = world_add.render_views(anchors_add)
    views_mul = world_mul.render_views(anchors_mul)

    assert set(views_add.keys()) == {"tokens", "onehot", "binary"}
    assert_anchor_alignment(
        anchors_add,
        views_add["tokens"],
        views_add["onehot"],
        views_add["binary"],
    )

    bit_w = binary_bit_width(p)
    assert bit_w == 4  # p=11 -> max value 10 -> 4 bits

    # Check shapes, dtypes, ranges, and read-only freeze.
    tok = views_add["tokens"].data
    oh = views_add["onehot"].data
    bin_v = views_add["binary"].data

    assert tok.shape == (p * p, 2)
    assert tok.dtype == np.int64
    assert int(np.min(tok)) == 0 and int(np.max(tok)) == p - 1

    assert oh.shape == (p * p, 2 * p)
    assert oh.dtype == np.float32
    np.testing.assert_allclose(np.sum(oh, axis=1), np.full(p * p, 2.0, dtype=np.float32), atol=0.0)

    assert bin_v.shape == (p * p, 2 * bit_w)
    assert bin_v.dtype == np.float32
    assert set(np.unique(bin_v).tolist()).issubset({0.0, 1.0})

    for view in views_add.values():
        assert view.data.flags.writeable is False
        with pytest.raises(ValueError):
            view.data[0, 0] = 0

    # Exact MSB-first check for (a=6, b=9) with p=11 (4 bits): 6=0110, 9=1001.
    msb_sample = render_binary_view(np.array([6]), np.array([9]), p=p)
    np.testing.assert_array_equal(
        msb_sample[0],
        np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )

    # Full round-trip decode_binary_view over all p^2 pairs.
    a_exp, b_exp = decode_pair_ids(all_ids, p)
    a_dec, b_dec = decode_binary_view(bin_v, p)
    assert np.array_equal(a_dec, a_exp)
    assert np.array_equal(b_dec, b_exp)

    # Zero target leakage: add vs mul must produce bit-identical observation views,
    # while targets differ.
    for key in ("tokens", "onehot", "binary"):
        assert np.array_equal(views_add[key].data, views_mul[key].data)

    targets_add = world_add.targets_for_anchors(anchors_add)
    targets_mul = world_mul.targets_for_anchors(anchors_mul)
    assert targets_add.shape == (p * p,) and targets_add.dtype == np.int64
    assert targets_mul.shape == (p * p,) and targets_mul.dtype == np.int64
    assert np.array_equal(targets_add, (a_exp + b_exp) % p)
    assert np.array_equal(targets_mul, (a_exp * b_exp) % p)
    assert not np.array_equal(targets_add, targets_mul)


def test_ground_truth_charts_metadata_and_s1_connectivity() -> None:
    """R8A1-4 (5a): S^1 and T^2 chart metadata, determinism, and single-component S^1 ring."""
    world = ModularArithWorld(p=59, operation="add")
    _, val = world.sample_split_anchors(train_fraction=0.4, seed=42)
    eval_anchors = world.subsample_anchors(val, n=240, seed=42)

    s1_chart = world.ground_truth_chart(eval_anchors, k=15)
    s1_chart_repeat = world.ground_truth_chart(eval_anchors, k=15)
    t2_chart = world.torus_ground_truth_chart(eval_anchors, k=15)

    assert s1_chart.source_id == world.world_id
    assert s1_chart.layer_name == "ground_truth_s1"
    assert t2_chart.source_id == world.world_id
    assert t2_chart.layer_name == "ground_truth_t2"
    assert np.array_equal(s1_chart.neighbors, s1_chart_repeat.neighbors)
    assert np.array_equal(s1_chart.weights, s1_chart_repeat.weights)

    # Verify mean primary distance > 0 and single connected S^1 ring component.
    a_eval, b_eval = decode_pair_ids(eval_anchors.anchor_ids, world.p)
    s1_dist = target_circle_distance_matrix(a_eval, b_eval, world.p, operation="add")
    s1_knn_dists = np.take_along_axis(s1_dist, s1_chart.neighbors, axis=1)
    assert float(np.mean(s1_knn_dists)) > 0.0
    assert _count_undirected_components(s1_chart.neighbors) == 1

    t2_dist = torus_distance_matrix(a_eval, b_eval, world.p)
    t2_knn_dists = np.take_along_axis(t2_dist, t2_chart.neighbors, axis=1)
    assert float(np.mean(t2_knn_dists)) > 0.0
    assert _count_undirected_components(t2_chart.neighbors) == 1


def test_degenerate_equivalence_class_fallback() -> None:
    """R8A1-4 (5b): Degenerate all-zero k-NN primary distances fall back cleanly to finite weight 1.0."""
    world = ModularArithWorld(p=23, operation="add")
    all_anchors = world.sample_anchors(n=world.n_total_pairs, seed=0)

    # Every residue class c has 23 pairs, so k=10 fills all 10 neighbors with d_S1 == 0.
    s1_chart = world.ground_truth_chart(all_anchors, k=10)
    a_all, b_all = decode_pair_ids(all_anchors.anchor_ids, world.p)
    s1_dist = target_circle_distance_matrix(a_all, b_all, world.p, operation="add")
    knn_dists = np.take_along_axis(s1_dist, s1_chart.neighbors, axis=1)

    assert float(np.max(knn_dists)) == 0.0
    assert bool(np.all(np.isfinite(s1_chart.weights)))
    assert bool(np.all(s1_chart.weights > 0.0))
    np.testing.assert_allclose(s1_chart.weights, np.ones_like(s1_chart.weights), atol=0.0)


def test_torus_wraparound_boundary_neighbors() -> None:
    """R8A1-4 (5c): T^2 chart wraps across cyclic boundary (0, 0) <-> (p-1, 0), (0, p-1)."""
    p = 7
    world = ModularArithWorld(p=p, operation="add")
    all_anchors = world.sample_anchors(n=p * p, seed=0)

    # Confirm 1D cyclic distance wraps properly across 0 and p-1.
    assert float(cyclic_distance_1d(0, p - 1, p)) == 1.0
    assert float(cyclic_distance_1d(1, p - 1, p)) == 2.0

    t2_chart = world.torus_ground_truth_chart(all_anchors, k=4)
    # anchor_ids are strictly sorted 0..p^2-1, so index 0 is (a=0, b=0).
    origin_neighbors = t2_chart.neighbors[0]
    a_nb, b_nb = decode_pair_ids(all_anchors.anchor_ids[origin_neighbors], p)
    neighbor_pairs = set(zip(a_nb.tolist(), b_nb.tolist()))

    assert neighbor_pairs == {(p - 1, 0), (1, 0), (0, p - 1), (0, 1)}


def test_core_consensus_and_null_calibration_integration() -> None:
    """R8A1-4 (5d): LocalCharts integrate cleanly with ghost.core null calibration and consensus."""
    world = ModularArithWorld(p=23, operation="add")
    _, val = world.sample_split_anchors(train_fraction=0.4, seed=42)
    eval_anchors = world.subsample_anchors(val, n=120, seed=42)

    s1_chart = world.ground_truth_chart(eval_anchors, k=10)
    t2_chart = world.torus_ground_truth_chart(eval_anchors, k=10)

    calib = calibrate_pair(s1_chart, s1_chart, n_permutations=100, seed=0, mode="jaccard")
    assert calib.calibrated_score == pytest.approx(1.0)
    assert calib.p_value < 0.05

    cross_calib = calibrate_pair(s1_chart, t2_chart, n_permutations=100, seed=0, mode="jaccard")
    assert np.isfinite(cross_calib.calibrated_score)
    assert 0.0 <= cross_calib.p_value <= 1.0

    from ghost.core import LocalChart

    probe_chart = LocalChart(
        source_id="probe_s1_mirror",
        layer_name="probe",
        anchor_ids=s1_chart.anchor_ids,
        k=s1_chart.k,
        neighbors=s1_chart.neighbors,
        weights=s1_chart.weights,
    )
    consensus = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[s1_chart, probe_chart],
        min_agreement=0.5,
        mutual=False,
        n_permutations=100,
        seed=0,
        mode="jaccard",
    )
    assert consensus.ghost is not None
    assert consensus.ghost.world_id == world.world_id
    assert consensus.ghost.n_anchors == eval_anchors.n_anchors
    assert consensus.ghost.n_edges >= 1
    assert consensus.mean_calibrated_alignment == pytest.approx(1.0)
