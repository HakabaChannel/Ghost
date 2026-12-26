"""Verification tests for Phase U-1 Task B-2: reliability-weighted consensus and probe extensions."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.core.consensus import ConsensusResult, extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.types import EmbeddingBundle, LocalChart
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.probes import AlignmentProbeReport, run_alignment_probe

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_symmetric_chart(
    source_id: str,
    edge_pairs: list[tuple[int, int]],
    n_anchors: int = 6,
    layer_name: str = "latent",
) -> LocalChart:
    """Build a k=2 LocalChart whose directed edges are exactly the union of undirected ``edge_pairs``."""
    adj: dict[int, list[int]] = {i: [] for i in range(n_anchors)}
    for u, v in edge_pairs:
        adj[u].append(v)
        adj[v].append(u)
    neighbors = np.array([sorted(adj[i]) for i in range(n_anchors)], dtype=np.int64)
    assert neighbors.shape == (n_anchors, 2)
    weights = np.ones((n_anchors, 2), dtype=np.float64)
    return LocalChart(
        source_id=source_id,
        layer_name=layer_name,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        k=2,
        neighbors=neighbors,
        weights=weights,
    )


def _edge_set(ghost: Any) -> set[tuple[int, int]]:
    assert ghost is not None
    return {(int(u), int(v)) for u, v in ghost.adjacency_indices}


def _imported_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                found.add(node.module)
    return found


def _has_forbidden_prefix(modules: set[str], forbidden: tuple[str, ...]) -> list[str]:
    violations: list[str] = []
    for mod in sorted(modules):
        for prefix in forbidden:
            if mod == prefix or mod.startswith(f"{prefix}."):
                violations.append(mod)
    return violations


def test_equal_weight_equivalence() -> None:
    """Uniform reliability weights in list, ndarray, and mapping forms match unweighted consensus."""
    anchor_ids = np.arange(16, dtype=np.int64)
    rng = np.random.default_rng(101)
    base_pts = rng.normal(size=(16, 4))
    charts = [
        build_local_chart(
            EmbeddingBundle(
                body_id=f"b{i}",
                layer_name="latent",
                anchor_ids=anchor_ids,
                embeddings=base_pts + 0.08 * rng.normal(size=base_pts.shape),
            ),
            k=4,
            metric="euclidean",
        )
        for i in range(1, 4)
    ]

    ref = extract_consensus_ghost(
        world_id="eq_world",
        charts=charts,
        min_agreement=0.6,
        mutual=True,
        n_permutations=40,
        seed=13,
    )
    assert ref.ghost is not None

    variants: list[Any] = [
        [1.0, 1.0, 1.0],
        [3.0, 3.0, 3.0],
        np.array([0.5, 0.5, 0.5], dtype=np.float64),
        {"b1": 2.0, "b2": 2.0, "b3": 2.0},
        {"b3": 7.5, "b1": 7.5, "b2": 7.5},
    ]
    for weights in variants:
        res = extract_consensus_ghost(
            world_id="eq_world",
            charts=charts,
            min_agreement=0.6,
            mutual=True,
            n_permutations=40,
            seed=13,
            body_reliability_weights=weights,
        )
        assert res.ghost is not None
        assert np.array_equal(res.ghost.adjacency_indices, ref.ghost.adjacency_indices)
        np.testing.assert_allclose(
            res.ghost.edge_weights, ref.ghost.edge_weights, atol=1e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            res.edge_agreement_ratios, ref.edge_agreement_ratios, atol=1e-12, rtol=0.0
        )
        assert res.mean_calibrated_alignment == pytest.approx(
            ref.mean_calibrated_alignment, abs=1e-12
        )
        assert res.ghost.null_baseline_mean == pytest.approx(
            ref.ghost.null_baseline_mean, abs=1e-12
        )
        assert res.ghost.null_baseline_std == pytest.approx(
            ref.ghost.null_baseline_std, abs=1e-12
        )


def test_reliability_weights_suppress_noisy_bodies_and_exclude_zero_weight() -> None:
    """High-trust bodies rescue true edges and drop noisy edges; zero-weight body has zero edge effect."""
    true_pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    fake_pairs = [(0, 3), (3, 2), (2, 4), (4, 1), (1, 5), (5, 0)]

    expected_true_dir = {(u, v) for u, v in true_pairs} | {(v, u) for u, v in true_pairs}
    expected_fake_dir = {(u, v) for u, v in fake_pairs} | {(v, u) for u, v in fake_pairs}
    assert expected_true_dir.isdisjoint(expected_fake_dir)

    ch_t1 = _make_symmetric_chart("t1", true_pairs)
    ch_t2 = _make_symmetric_chart("t2", true_pairs)
    ch_n1 = _make_symmetric_chart("n1", fake_pairs)
    ch_n2 = _make_symmetric_chart("n2", fake_pairs)
    charts4 = [ch_t1, ch_t2, ch_n1, ch_n2]

    # Equal majority voting at min_agreement=0.67 drops all edges (each gets 0.5).
    unweighted = extract_consensus_ghost(
        world_id="noisy_world",
        charts=charts4,
        min_agreement=0.67,
        mutual=True,
        n_permutations=30,
        seed=5,
    )
    assert unweighted.ghost is None

    # Reliability weighting rescues true edges (weight=0.8) and excludes fake edges (weight=0.2).
    weighted = extract_consensus_ghost(
        world_id="noisy_world",
        charts=charts4,
        min_agreement=0.67,
        mutual=True,
        n_permutations=30,
        seed=5,
        body_reliability_weights={"t1": 0.4, "t2": 0.4, "n1": 0.1, "n2": 0.1},
    )
    assert weighted.ghost is not None
    assert _edge_set(weighted.ghost) == expected_true_dir
    np.testing.assert_allclose(weighted.ghost.edge_weights, 0.8, atol=1e-12)
    np.testing.assert_allclose(weighted.edge_agreement_ratios, 0.8, atol=1e-12)
    # Pairwise calibration summaries remain unweighted across all 6 pairs.
    assert len(weighted.pairwise_calibrations) == 6
    assert weighted.mean_calibrated_alignment == pytest.approx(
        unweighted.mean_calibrated_alignment, abs=1e-12
    )

    # Zero-weight exclusion: adding n1 with weight=0.0 matches [t1, t2] consensus exactly.
    ref_two = extract_consensus_ghost(
        world_id="zero_w_world",
        charts=[ch_t1, ch_t2],
        min_agreement=0.1,
        mutual=True,
        n_permutations=20,
        seed=9,
    )
    with_zero = extract_consensus_ghost(
        world_id="zero_w_world",
        charts=[ch_t1, ch_t2, ch_n1],
        min_agreement=0.1,
        mutual=True,
        n_permutations=20,
        seed=9,
        body_reliability_weights={"t1": 0.5, "t2": 0.5, "n1": 0.0},
    )
    assert ref_two.ghost is not None and with_zero.ghost is not None
    assert np.array_equal(with_zero.ghost.adjacency_indices, ref_two.ghost.adjacency_indices)
    np.testing.assert_allclose(
        with_zero.ghost.edge_weights, ref_two.ghost.edge_weights, atol=1e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        with_zero.edge_agreement_ratios, ref_two.edge_agreement_ratios, atol=1e-12, rtol=0.0
    )


def test_reliability_weight_strict_validation() -> None:
    """Invalid body_reliability_weights inputs raise ValueError."""
    true_pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    charts = [_make_symmetric_chart(f"b{i}", true_pairs) for i in range(1, 4)]

    bad_inputs: list[Any] = [
        [True, False, True],
        np.array([True, True, False]),
        {"b1": True, "b2": 1.0, "b3": 1.0},
        [1.0, -0.1, 1.0],
        {"b1": -0.5, "b2": 1.0, "b3": 1.0},
        [float("nan"), 1.0, 1.0],
        [float("inf"), 1.0, 1.0],
        [float("-inf"), 1.0, 1.0],
        [0.0, 0.0, 0.0],
        {"b1": 0.0, "b2": 0.0, "b3": 0.0},
        [1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        np.ones((1, 3), dtype=np.float64),
        np.array(1.0, dtype=np.float64),
        "123",
        b"123",
        bytearray(b"\x01\x02\x03"),
        {"b1": 1.0, "b2": 1.0},
        {"b1": 1.0, "b2": 1.0, "b3": 1.0, "b4": 1.0},
        {"b1": 1.0, "b2": 1.0, "bx": 1.0},
        {1.0, 2.0, 3.0},
        1.0,
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            extract_consensus_ghost(
                world_id="bad_w_world",
                charts=charts,
                min_agreement=0.5,
                mutual=True,
                n_permutations=10,
                seed=0,
                body_reliability_weights=bad,
            )


def test_unanimous_weighted_consensus_preserves_min_agreement_one() -> None:
    """Unanimous edges remain exact 1.0 (not 1 - 2e-16) for N=6/7 bodies at min_agreement=1.0."""
    true_pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    expected_dir = {(u, v) for u, v in true_pairs} | {(v, u) for u, v in true_pairs}
    for n_bodies in (6, 7):
        charts = [_make_symmetric_chart(f"b{i}", true_pairs) for i in range(n_bodies)]
        ref = extract_consensus_ghost(
            world_id="unanimous_world",
            charts=charts,
            min_agreement=1.0,
            mutual=True,
            n_permutations=10,
            seed=0,
        )
        assert ref.ghost is not None
        assert _edge_set(ref.ghost) == expected_dir

        for w in (
            [1.0] * n_bodies,
            [float(i + 1) * 0.1 for i in range(n_bodies)],
        ):
            res = extract_consensus_ghost(
                world_id="unanimous_world",
                charts=charts,
                min_agreement=1.0,
                mutual=True,
                n_permutations=10,
                seed=0,
                body_reliability_weights=w,
            )
            assert res.ghost is not None
            assert _edge_set(res.ghost) == expected_dir
            np.testing.assert_array_equal(res.ghost.edge_weights, np.ones(len(expected_dir)))

    # Including a dissenting zero-weight body still yields exact 1.0 for unanimous positive bodies.
    fake_pairs = [(0, 3), (3, 2), (2, 4), (4, 1), (1, 5), (5, 0)]
    charts_with_zero = [
        *[_make_symmetric_chart(f"b{i}", true_pairs) for i in range(7)],
        _make_symmetric_chart("noise_zero", fake_pairs),
    ]
    res_zero = extract_consensus_ghost(
        world_id="unanimous_zero_world",
        charts=charts_with_zero,
        min_agreement=1.0,
        mutual=True,
        n_permutations=10,
        seed=0,
        body_reliability_weights=[1.0] * 7 + [0.0],
    )
    assert res_zero.ghost is not None
    assert _edge_set(res_zero.ghost) == expected_dir
    np.testing.assert_array_equal(res_zero.ghost.edge_weights, np.ones(len(expected_dir)))


def test_select_best_ghost_layers_e2e_integration() -> None:
    """body_reliability_weights from select_best_ghost_layers flows cleanly into consensus & probe."""
    rng = np.random.default_rng(2026)
    n_anchors = 24
    anchor_ids = np.arange(n_anchors, dtype=np.int64)
    latent = rng.normal(size=(n_anchors, 3))
    rot_b = np.linalg.qr(rng.normal(size=(3, 3)))[0]

    layer_bundles: dict[str, dict[str, EmbeddingBundle]] = {
        "b1": {
            "early": EmbeddingBundle("b1", "early", anchor_ids, rng.normal(size=(n_anchors, 3))),
            "latent": EmbeddingBundle("b1", "latent", anchor_ids, latent),
        },
        "b2": {
            "early": EmbeddingBundle("b2", "early", anchor_ids, rng.normal(size=(n_anchors, 3))),
            "latent": EmbeddingBundle(
                "b2", "latent", anchor_ids, latent @ rot_b + 0.05 * rng.normal(size=latent.shape)
            ),
        },
        "b3": {
            "early": EmbeddingBundle("b3", "early", anchor_ids, rng.normal(size=(n_anchors, 3))),
            "latent": EmbeddingBundle(
                "b3", "latent", anchor_ids, rng.normal(size=(n_anchors, 3))
            ),
        },
    }
    layer_charts = {
        bid: {
            lname: build_local_chart(bundle, k=4, metric="euclidean")
            for lname, bundle in layers.items()
        }
        for bid, layers in layer_bundles.items()
    }

    sel = select_best_ghost_layers(layer_charts, n_permutations=40, seed=7)
    assert isinstance(sel.body_reliability_weights, dict)
    assert sum(sel.body_reliability_weights.values()) == pytest.approx(1.0, abs=1e-6)

    selected_charts = [layer_charts[bid][lname] for bid, lname in sel.selected_layers.items()]
    selected_bundles = {bid: layer_bundles[bid][lname] for bid, lname in sel.selected_layers.items()}
    gt_chart = build_local_chart(
        EmbeddingBundle("gt", "latent", anchor_ids, latent), k=4, metric="euclidean"
    )

    cons = extract_consensus_ghost(
        world_id="e2e_world",
        charts=selected_charts,
        min_agreement=0.5,
        mutual=True,
        n_permutations=30,
        seed=11,
        body_reliability_weights=sel.body_reliability_weights,
    )
    assert isinstance(cons, ConsensusResult)
    assert cons.ghost is not None
    assert bool(np.all(cons.ghost.edge_weights >= 0.5))
    assert bool(np.all(cons.ghost.edge_weights <= 1.0))

    probe = run_alignment_probe(
        world_id="e2e_world",
        bodies_embeddings=selected_bundles,
        gt_chart=gt_chart,
        k=4,
        metric="euclidean",
        min_agreement=0.5,
        n_permutations=30,
        seed=11,
        mutual=True,
        body_reliability_weights=sel.body_reliability_weights,
    )
    assert isinstance(probe, AlignmentProbeReport)
    assert probe.consensus.ghost is not None
    assert probe.mutual is True
    assert probe.to_dict()["mutual"] is True
    assert np.array_equal(
        probe.consensus.ghost.adjacency_indices, cons.ghost.adjacency_indices
    )
    np.testing.assert_allclose(
        probe.consensus.ghost.edge_weights, cons.ghost.edge_weights, atol=1e-12, rtol=0.0
    )


def test_run_alignment_probe_mutual_flag_and_validation() -> None:
    """Asymmetric k-NN geometry yields strictly more edges for mutual=False than mutual=True."""
    rng = np.random.default_rng(77)
    # Tight cluster of 8 points near origin + 4 far outliers that point inward without reciprocation.
    cluster = 0.05 * rng.normal(size=(8, 2))
    outliers = np.array(
        [[5.0, 0.0], [-5.0, 0.0], [0.0, 5.0], [0.0, -5.0]],
        dtype=np.float64,
    )
    pts = np.vstack([cluster, outliers])
    anchor_ids = np.arange(pts.shape[0], dtype=np.int64)

    bundle_a = EmbeddingBundle("a", "latent", anchor_ids, pts)
    bundle_b = EmbeddingBundle("b", "latent", anchor_ids, pts + 0.001 * rng.normal(size=pts.shape))
    gt_chart = build_local_chart(bundle_a, k=3, metric="euclidean")

    rep_true = run_alignment_probe(
        world_id="asym_world",
        bodies_embeddings={"a": bundle_a, "b": bundle_b},
        gt_chart=gt_chart,
        k=3,
        metric="euclidean",
        min_agreement=0.8,
        n_permutations=20,
        seed=3,
        mutual=True,
    )
    rep_false = run_alignment_probe(
        world_id="asym_world",
        bodies_embeddings={"a": bundle_a, "b": bundle_b},
        gt_chart=gt_chart,
        k=3,
        metric="euclidean",
        min_agreement=0.8,
        n_permutations=20,
        seed=3,
        mutual=False,
    )
    assert rep_true.consensus.ghost is not None
    assert rep_false.consensus.ghost is not None
    assert rep_false.consensus.ghost.n_edges > rep_true.consensus.ghost.n_edges
    assert rep_true.mutual is True
    assert rep_true.to_dict()["mutual"] is True
    assert rep_false.mutual is False
    assert rep_false.to_dict()["mutual"] is False

    for bad_mutual in (1, 0, "true", None):
        with pytest.raises(ValueError):
            run_alignment_probe(
                world_id="asym_world",
                bodies_embeddings={"a": bundle_a, "b": bundle_b},
                gt_chart=gt_chart,
                k=3,
                metric="euclidean",
                mutual=bad_mutual,  # type: ignore[arg-type]
            )


def test_run_alignment_probe_alias_mapping_keys() -> None:
    """Mapping keys aliasing bundle.body_id resolve properly for body_reliability_weights."""
    anchor_ids = np.arange(6, dtype=np.int64)
    # Two distinct 1D point layouts inducing distinct mutual k=2 neighborhoods.
    emb_a = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]], dtype=np.float64)
    emb_b = np.array([[0.0], [10.0], [20.0], [1.0], [11.0], [21.0]], dtype=np.float64)

    bundle_a = EmbeddingBundle("orig_a", "latent", anchor_ids, emb_a)
    bundle_b = EmbeddingBundle("orig_b", "latent", anchor_ids, emb_b)
    gt_chart = build_local_chart(bundle_a, k=2, metric="euclidean")

    chart_a = build_local_chart(bundle_a, k=2, metric="euclidean")
    chart_b = build_local_chart(bundle_b, k=2, metric="euclidean")
    mask_a = np.zeros((6, 6), dtype=bool)
    mask_b = np.zeros((6, 6), dtype=bool)
    for i in range(6):
        mask_a[i, chart_a.neighbors[i]] = True
        mask_b[i, chart_b.neighbors[i]] = True
    mutual_edges_a = {(int(u), int(v)) for u, v in zip(*np.nonzero(mask_a & mask_a.T))}
    mutual_edges_b = {(int(u), int(v)) for u, v in zip(*np.nonzero(mask_b & mask_b.T))}
    assert mutual_edges_a != mutual_edges_b

    bodies = {"alias_a": bundle_a, "alias_b": bundle_b}
    rep_favor_a = run_alignment_probe(
        world_id="alias_world",
        bodies_embeddings=bodies,
        gt_chart=gt_chart,
        k=2,
        metric="euclidean",
        min_agreement=0.8,
        n_permutations=20,
        seed=4,
        mutual=True,
        body_reliability_weights={"alias_a": 0.9, "alias_b": 0.1},
    )
    rep_favor_b = run_alignment_probe(
        world_id="alias_world",
        bodies_embeddings=bodies,
        gt_chart=gt_chart,
        k=2,
        metric="euclidean",
        min_agreement=0.8,
        n_permutations=20,
        seed=4,
        mutual=True,
        body_reliability_weights={"alias_a": 0.1, "alias_b": 0.9},
    )
    assert _edge_set(rep_favor_a.consensus.ghost) == mutual_edges_a
    assert _edge_set(rep_favor_b.consensus.ghost) == mutual_edges_b
    np.testing.assert_allclose(rep_favor_a.consensus.ghost.edge_weights, 0.9, atol=1e-12)
    np.testing.assert_allclose(rep_favor_b.consensus.ghost.edge_weights, 0.9, atol=1e-12)

    # Keys based on chart source_id also pass through and work cleanly.
    rep_source_keys = run_alignment_probe(
        world_id="alias_world",
        bodies_embeddings=bodies,
        gt_chart=gt_chart,
        k=2,
        metric="euclidean",
        min_agreement=0.8,
        n_permutations=20,
        seed=4,
        mutual=True,
        body_reliability_weights={"orig_a": 0.9, "orig_b": 0.1},
    )
    assert _edge_set(rep_source_keys.consensus.ghost) == mutual_edges_a


def test_three_body_near_uniform_min_agreement_cliff_and_default_contract() -> None:
    """Near-uniform 3-body reliability weights expose the 0.66/0.67 cliff vs smooth 0.60 retention."""
    sig = inspect.signature(extract_consensus_ghost)
    assert sig.parameters["min_agreement"].default == pytest.approx(0.67, abs=0.0)

    unanimous_pairs = [(0, 1), (3, 4)]
    b2_b3_pairs = [(1, 2), (2, 3), (4, 5), (5, 0)]
    b1_only_pairs = [(0, 2), (2, 4), (1, 5), (3, 5)]

    unanimous_dir = {(u, v) for u, v in unanimous_pairs} | {(v, u) for u, v in unanimous_pairs}
    b2_b3_dir = {(u, v) for u, v in b2_b3_pairs} | {(v, u) for u, v in b2_b3_pairs}
    b1_only_dir = {(u, v) for u, v in b1_only_pairs} | {(v, u) for u, v in b1_only_pairs}
    assert unanimous_dir.isdisjoint(b2_b3_dir)
    assert unanimous_dir.isdisjoint(b1_only_dir)
    assert b2_b3_dir.isdisjoint(b1_only_dir)

    charts = [
        _make_symmetric_chart("b1", unanimous_pairs + b1_only_pairs),
        _make_symmetric_chart("b2", unanimous_pairs + b2_b3_pairs),
        _make_symmetric_chart("b3", unanimous_pairs + b2_b3_pairs),
    ]
    weights = {"b1": 0.342, "b2": 0.331, "b3": 0.327}
    assert weights["b2"] + weights["b3"] == pytest.approx(0.658, abs=1e-12)

    # Recommended min_agreement=0.60 retains (b2, b3) 2-of-3 edges and unanimous edges,
    # while still rejecting single-body edges (<= 0.342).
    res_060 = extract_consensus_ghost(
        world_id="cliff_world",
        charts=charts,
        min_agreement=0.60,
        mutual=True,
        n_permutations=20,
        seed=17,
        body_reliability_weights=weights,
    )
    assert res_060.ghost is not None
    edges_060 = _edge_set(res_060.ghost)
    assert edges_060 == (unanimous_dir | b2_b3_dir)
    assert edges_060.isdisjoint(b1_only_dir)

    # At min_agreement=0.66 and default 0.67, (b2, b3) edges (weight sum 0.658) drop out in a cliff.
    res_066 = extract_consensus_ghost(
        world_id="cliff_world",
        charts=charts,
        min_agreement=0.66,
        mutual=True,
        n_permutations=20,
        seed=17,
        body_reliability_weights=weights,
    )
    res_default = extract_consensus_ghost(
        world_id="cliff_world",
        charts=charts,
        mutual=True,
        n_permutations=20,
        seed=17,
        body_reliability_weights=weights,
    )
    assert res_066.ghost is not None
    assert res_default.ghost is not None
    assert _edge_set(res_066.ghost) == unanimous_dir
    assert _edge_set(res_default.ghost) == unanimous_dir
    assert _edge_set(res_066.ghost).isdisjoint(b2_b3_dir)
    assert _edge_set(res_default.ghost).isdisjoint(b2_b3_dir)


def test_ast_import_boundaries() -> None:
    """INV-1 and domain-agnostic import boundaries hold for consensus.py and probes.py."""
    consensus_path = _REPO_ROOT / "src" / "ghost" / "core" / "consensus.py"
    consensus_mods = _imported_modules(consensus_path)
    assert _has_forbidden_prefix(
        consensus_mods,
        (
            "torch",
            "scipy",
            "ghost.eval",
            "ghost.worlds",
            "ghost.bodies",
            "ghost.viz",
            "ghost.genesis",
        ),
    ) == []
    consensus_tree = ast.parse(consensus_path.read_text(encoding="utf-8"), filename=str(consensus_path))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(consensus_tree))

    probes_mods = _imported_modules(_REPO_ROOT / "src" / "ghost" / "eval" / "probes.py")
    assert _has_forbidden_prefix(probes_mods, ("ghost.worlds", "scipy")) == []
