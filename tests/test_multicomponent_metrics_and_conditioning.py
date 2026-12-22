"""Verification tests for Phase U-1 Task B-1: multi-component & sparse-graph metrics and conditioning."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from ghost.core.types import GhostGraph
from ghost.eval.metrics import (
    HEAT_KERNEL_TIMES,
    GhostFingerprint,
    compute_ghost_fingerprint,
)
from ghost.genesis.conditioning import (
    GhostConditionConfig,
    GhostConditioner,
    extract_ghost_condition_vector,
)


def _build_disjoint_copies_ghost(
    block_edges: list[tuple[int, int]],
    *,
    block_size: int = 4,
    n_copies: int = 50,
    world_id: str = "disjoint_world",
    source_ids: tuple[str, ...] = ("b1", "b2"),
    edge_weight: float = 0.8,
    calibrated_score: float = 0.5,
    null_mean: float = 0.1,
    null_std: float = 0.02,
) -> GhostGraph:
    """Construct a GhostGraph consisting of ``n_copies`` disjoint identical blocks."""
    n_nodes = block_size * n_copies
    edges: list[tuple[int, int]] = []
    for c in range(n_copies):
        offset = c * block_size
        for u, v in block_edges:
            edges.append((offset + u, offset + v))
            edges.append((offset + v, offset + u))
    adj = np.asarray(edges, dtype=np.int64)
    weights = np.full(adj.shape[0], edge_weight, dtype=np.float64)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=source_ids,
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=null_mean,
        null_baseline_std=null_std,
        calibrated_alignment_score=calibrated_score,
    )


def _build_four_50_component_graphs() -> dict[str, GhostGraph]:
    """Build 50-component graphs (N=200, n_cc=50) for K4, C4, P4, and K1,3."""
    k4_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    c4_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    p4_edges = [(0, 1), (1, 2), (2, 3)]
    star_edges = [(0, 1), (0, 2), (0, 3)]
    return {
        "K4": _build_disjoint_copies_ghost(k4_edges, world_id="k4"),
        "C4": _build_disjoint_copies_ghost(c4_edges, world_id="c4"),
        "P4": _build_disjoint_copies_ghost(p4_edges, world_id="p4"),
        "K13": _build_disjoint_copies_ghost(star_edges, world_id="k13"),
    }


def _permute_ghost(ghost: GhostGraph, perm: np.ndarray) -> GhostGraph:
    adj = ghost.adjacency_indices
    new_adj = np.stack([perm[adj[:, 0]], perm[adj[:, 1]]], axis=1)
    edge_order = np.argsort(new_adj[:, 0] * ghost.n_anchors + new_adj[:, 1])
    return GhostGraph(
        world_id=ghost.world_id,
        anchor_ids=ghost.anchor_ids,
        source_ids=ghost.source_ids,
        adjacency_indices=new_adj[edge_order],
        edge_weights=ghost.edge_weights[edge_order],
        null_baseline_mean=ghost.null_baseline_mean,
        null_baseline_std=ghost.null_baseline_std,
        calibrated_alignment_score=ghost.calibrated_alignment_score,
    )


def _expected_heat_trace(block_eigs: tuple[float, ...]) -> tuple[float, ...]:
    arr = np.asarray(block_eigs, dtype=np.float64)
    return tuple(float(np.mean(np.exp(-t * arr))) for t in HEAT_KERNEL_TIMES)


def test_50_component_fingerprints_and_theoretical_values() -> None:
    """Whole spectrum[:8] collapses to 0.0 on 50-component graphs, while new metrics match theory."""
    graphs = _build_four_50_component_graphs()
    fps = {name: compute_ghost_fingerprint(g, n_eigenvalues=8) for name, g in graphs.items()}

    expected_entropy = math.log(50.0) / math.log(200.0)
    expected_specs = {
        "K4": (0.0, 4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0),
        "C4": (0.0, 1.0, 1.0, 2.0),
        "P4": (0.0, 0.5, 1.5, 2.0),
        "K13": (0.0, 1.0, 1.0, 2.0),
    }

    for name, fp in fps.items():
        assert fp.n_nodes == 200
        assert fp.n_connected_components == 50
        # Precondition: whole-graph leading spectrum is completely zero-collapsed.
        assert len(fp.laplacian_spectrum) == 8
        np.testing.assert_allclose(fp.laplacian_spectrum, 0.0, atol=1e-9)

        # All-nonzero spectrum retains positive eigenvalues from every component.
        assert len(fp.all_nonzero_laplacian_spectrum) == 8
        assert all(ev > 1e-3 for ev in fp.all_nonzero_laplacian_spectrum)
        expected_first_nz = expected_specs[name][1]
        assert fp.all_nonzero_laplacian_spectrum[0] == pytest.approx(expected_first_nz, abs=1e-6)

        # Heat-kernel trace matches exact normalized Laplacian block spectrum.
        assert len(fp.heat_kernel_trace) == len(HEAT_KERNEL_TIMES)
        np.testing.assert_allclose(
            fp.heat_kernel_trace,
            _expected_heat_trace(expected_specs[name]),
            atol=1e-6,
        )

        # Component distribution stats.
        assert fp.component_size_entropy == pytest.approx(expected_entropy, abs=1e-9)
        assert fp.component_size_quantiles == pytest.approx((0.02, 0.02, 0.02, 0.02), abs=1e-12)
        assert fp.isolated_node_ratio == pytest.approx(0.0, abs=1e-12)

        # JSON round-trip exactness.
        assert GhostFingerprint.from_json(fp.to_json()) == fp

    # Exact higher-order topology values.
    assert fps["K4"].transitivity == pytest.approx(1.0, abs=1e-9)
    assert fps["K4"].degree_assortativity == pytest.approx(0.0, abs=1e-9)
    assert fps["K4"].betti_1 == 150
    assert fps["K4"].cycle_rank_ratio == pytest.approx(0.5, abs=1e-9)
    assert fps["K4"].triangle_edge_ratio == pytest.approx(1.0, abs=1e-9)

    assert fps["C4"].transitivity == pytest.approx(0.0, abs=1e-9)
    assert fps["C4"].degree_assortativity == pytest.approx(0.0, abs=1e-9)
    assert fps["C4"].betti_1 == 50
    assert fps["C4"].cycle_rank_ratio == pytest.approx(0.25, abs=1e-9)
    assert fps["C4"].triangle_edge_ratio == pytest.approx(0.0, abs=1e-9)

    assert fps["P4"].transitivity == pytest.approx(0.0, abs=1e-9)
    assert fps["P4"].degree_assortativity == pytest.approx(-0.5, abs=1e-9)
    assert fps["P4"].betti_1 == 0
    assert fps["P4"].cycle_rank_ratio == pytest.approx(0.0, abs=1e-9)
    assert fps["P4"].triangle_edge_ratio == pytest.approx(0.0, abs=1e-9)

    assert fps["K13"].transitivity == pytest.approx(0.0, abs=1e-9)
    assert fps["K13"].degree_assortativity == pytest.approx(-1.0, abs=1e-9)
    assert fps["K13"].betti_1 == 0
    assert fps["K13"].cycle_rank_ratio == pytest.approx(0.0, abs=1e-9)
    assert fps["K13"].triangle_edge_ratio == pytest.approx(0.0, abs=1e-9)

    # Confirm all 4 families produce distinct higher-order/spectral signatures.
    signatures = {
        name: (
            round(fp.all_nonzero_laplacian_spectrum[0], 4),
            round(fp.transitivity, 4),
            round(fp.degree_assortativity, 4),
            fp.betti_1,
            round(fp.triangle_edge_ratio, 4),
        )
        for name, fp in fps.items()
    }
    assert len(set(signatures.values())) == 4


def test_50_component_conditioning_separates_all_pairs_and_is_invariant() -> None:
    """Condition vectors separate all 4 50-component topologies and preserve permutation/ID invariance."""
    graphs = _build_four_50_component_graphs()
    names = ["K4", "C4", "P4", "K13"]
    vecs = {name: extract_ghost_condition_vector(graphs[name]) for name in names}

    for name, vec in vecs.items():
        assert vec.dtype == np.float32
        assert bool(np.all(np.isfinite(vec)))
        assert float(np.linalg.norm(vec)) > 0.1, f"{name} collapsed near zero"

    for a, b in itertools.combinations(names, 2):
        dist = float(np.linalg.norm(vecs[a] - vecs[b]))
        assert dist > 0.3, f"Expected separation > 0.3 between {a} and {b}, got {dist:.4f}"

    cond = GhostConditioner()
    mat = cond.fit_transform([graphs[n] for n in names])
    assert mat.shape[0] == 4
    assert bool(np.all(np.isfinite(mat)))
    for i, j in itertools.combinations(range(4), 2):
        z_dist = float(np.linalg.norm(mat[i] - mat[j]))
        assert z_dist > 0.5, (
            f"Expected standardized separation > 0.5 between {names[i]} and {names[j]}, got {z_dist:.4f}"
        )

    # Node permutation invariance (atol=1e-5) and ID-rewriting bit equality on 50-component graphs.
    rng = np.random.default_rng(202612)
    for name in names:
        g = graphs[name]
        base_vec = vecs[name]
        for _ in range(3):
            perm = rng.permutation(g.n_anchors)
            g_perm = _permute_ghost(g, perm)
            np.testing.assert_allclose(
                extract_ghost_condition_vector(g_perm), base_vec, atol=1e-5, rtol=0.0
            )
        g_renamed = GhostGraph(
            world_id="completely_renamed_world",
            anchor_ids=np.array([f"uid_{idx:05d}" for idx in range(g.n_anchors)]),
            source_ids=("other_src_x", "other_src_y", "other_src_z"),
            adjacency_indices=g.adjacency_indices,
            edge_weights=g.edge_weights,
            null_baseline_mean=g.null_baseline_mean,
            null_baseline_std=g.null_baseline_std,
            calibrated_alignment_score=g.calibrated_alignment_score,
        )
        assert np.array_equal(extract_ghost_condition_vector(g_renamed), base_vec)


def test_legacy_from_dict_backward_compatibility() -> None:
    """Legacy payloads missing U-1 keys deserialize cleanly without dimension mismatch."""
    g = _build_disjoint_copies_ghost([(0, 1), (1, 2), (2, 0)], block_size=3, n_copies=4)
    fp = compute_ghost_fingerprint(g, n_eigenvalues=6)
    legacy_fp_dict = fp.to_dict()
    for key in (
        "all_nonzero_laplacian_spectrum",
        "heat_kernel_trace",
        "component_size_entropy",
        "component_size_quantiles",
        "isolated_node_ratio",
        "transitivity",
        "degree_assortativity",
        "betti_1",
        "cycle_rank_ratio",
        "triangle_edge_ratio",
    ):
        legacy_fp_dict.pop(key)
    restored_fp = GhostFingerprint.from_dict(legacy_fp_dict)
    assert restored_fp.all_nonzero_laplacian_spectrum == ()
    assert restored_fp.heat_kernel_trace == ()
    assert restored_fp.component_size_entropy == 0.0
    assert restored_fp.component_size_quantiles == ()
    assert restored_fp.isolated_node_ratio == 0.0
    assert restored_fp.transitivity == 0.0
    assert restored_fp.degree_assortativity == 0.0
    assert restored_fp.betti_1 == 0
    assert restored_fp.cycle_rank_ratio == 0.0
    assert restored_fp.triangle_edge_ratio == 0.0

    # Legacy GhostConditionConfig dict omits the 3 new flags -> all 3 must default to False.
    legacy_cfg_dict = {"n_eigs": 8, "include_lcc_spectrum": True, "eps": 1e-6}
    legacy_cfg = GhostConditionConfig.from_dict(legacy_cfg_dict)
    assert legacy_cfg.include_all_nonzero_spectrum is False
    assert legacy_cfg.include_multicomponent_topology is False
    assert legacy_cfg.include_anchor_relative_features is False
    # Legacy dim: 8 (lap) + 8 (lcc) + 1 (fiedler) + 4 (topo) + 6 (deg) + 6 (ew) + 3 (cal) = 36.
    legacy_vec = extract_ghost_condition_vector(g, legacy_cfg)
    assert legacy_vec.shape == (36,)

    # Legacy fitted GhostConditioner dict preserves dim=36 and transforms cleanly.
    g2 = _build_disjoint_copies_ghost([(0, 1), (1, 2)], block_size=3, n_copies=4)
    old_cond = GhostConditioner(legacy_cfg)
    old_cond.fit([g, g2])
    old_payload = old_cond.to_dict()
    for key in (
        "include_all_nonzero_spectrum",
        "include_multicomponent_topology",
        "include_anchor_relative_features",
    ):
        old_payload["config"].pop(key)
    restored_cond = GhostConditioner.from_dict(old_payload)
    assert restored_cond.feature_dim == 36
    assert restored_cond.config.include_all_nonzero_spectrum is False
    assert restored_cond.config.include_multicomponent_topology is False
    assert restored_cond.config.include_anchor_relative_features is False
    np.testing.assert_array_equal(restored_cond.transform(g), old_cond.transform(g))

    # New default GhostConditionConfig enables all 3 new feature blocks.
    default_cfg = GhostConditionConfig()
    assert default_cfg.include_all_nonzero_spectrum is True
    assert default_cfg.include_multicomponent_topology is True
    assert default_cfg.include_anchor_relative_features is True
    assert set(default_cfg.to_dict().keys()) == {
        "n_eigs",
        "include_lcc_spectrum",
        "eps",
        "include_all_nonzero_spectrum",
        "include_multicomponent_topology",
        "include_anchor_relative_features",
    }


def test_condition_config_ofat_toggles() -> None:
    """Toggling each GhostConditionConfig field changes vector dimension and values predictably."""
    graphs = _build_four_50_component_graphs()
    g_k4 = graphs["K4"]
    g_p4 = graphs["P4"]
    base_cfg = GhostConditionConfig(n_eigs=8)
    base_vec = extract_ghost_condition_vector(g_k4, base_cfg)
    # 8 (lap) + 8 (lcc) + 1 (fiedler) + 8 (all_nz) + 4 (topo) + 15 (mc) + 6 (deg) + 6 (ew) + 16 (anchor) + 3 (cal) = 75.
    assert base_vec.shape == (75,)

    # 1. include_all_nonzero_spectrum
    v_no_nz = extract_ghost_condition_vector(
        g_k4, GhostConditionConfig(n_eigs=8, include_all_nonzero_spectrum=False)
    )
    assert v_no_nz.shape == (75 - 8,)
    assert np.any(base_vec[17:25] > 0.0)

    # 2. include_multicomponent_topology
    v_no_mc = extract_ghost_condition_vector(
        g_k4, GhostConditionConfig(n_eigs=8, include_multicomponent_topology=False)
    )
    assert v_no_mc.shape == (75 - 15,)
    assert float(np.linalg.norm(base_vec[29:44])) > 0.0

    # 3. include_anchor_relative_features
    v_no_ar = extract_ghost_condition_vector(
        g_p4, GhostConditionConfig(n_eigs=8, include_anchor_relative_features=False)
    )
    v_p4_base = extract_ghost_condition_vector(g_p4, base_cfg)
    assert v_no_ar.shape == (75 - 16,)
    assert float(np.linalg.norm(v_p4_base[56:72])) > 0.0

    # 4. include_lcc_spectrum
    v_no_lcc = extract_ghost_condition_vector(
        g_k4, GhostConditionConfig(n_eigs=8, include_lcc_spectrum=False)
    )
    assert v_no_lcc.shape == (75 - 9,)

    # 5. n_eigs
    v_eig4 = extract_ghost_condition_vector(g_k4, GhostConditionConfig(n_eigs=4))
    assert v_eig4.shape == (75 - 3 * 4,)


def test_extreme_cases_and_strict_validation() -> None:
    """Extreme graphs remain finite with exact JSON round-trips; invalid inputs raise ValueError."""
    # ghost=None
    fp_none = compute_ghost_fingerprint(None, n_eigenvalues=8)
    assert fp_none.all_nonzero_laplacian_spectrum == ()
    assert fp_none.heat_kernel_trace == ()
    assert fp_none.component_size_quantiles == ()
    assert fp_none.component_size_entropy == 0.0
    assert fp_none.isolated_node_ratio == 0.0
    assert fp_none.transitivity == 0.0
    assert fp_none.degree_assortativity == 0.0
    assert fp_none.betti_1 == 0
    assert fp_none.cycle_rank_ratio == 0.0
    assert fp_none.triangle_edge_ratio == 0.0
    assert GhostFingerprint.from_json(fp_none.to_json()) == fp_none

    # Single edge: N=2, E=1
    g_single = GhostGraph(
        world_id="single_edge",
        anchor_ids=np.arange(2, dtype=np.int64),
        source_ids=("b1", "b2"),
        adjacency_indices=np.array([[0, 1], [1, 0]], dtype=np.int64),
        edge_weights=np.array([0.7, 0.7], dtype=np.float64),
        null_baseline_mean=0.05,
        null_baseline_std=0.01,
        calibrated_alignment_score=0.4,
    )
    fp_single = compute_ghost_fingerprint(g_single, n_eigenvalues=6)
    assert fp_single.all_nonzero_laplacian_spectrum == pytest.approx((2.0,), abs=1e-9)
    assert fp_single.component_size_entropy == pytest.approx(0.0, abs=1e-12)
    assert fp_single.component_size_quantiles == pytest.approx((1.0, 1.0, 1.0, 1.0), abs=1e-12)
    assert fp_single.isolated_node_ratio == pytest.approx(0.0, abs=1e-12)
    assert fp_single.betti_1 == 0
    assert fp_single.cycle_rank_ratio == pytest.approx(0.0, abs=1e-12)
    assert fp_single.triangle_edge_ratio == pytest.approx(0.0, abs=1e-12)
    assert GhostFingerprint.from_json(fp_single.to_json()) == fp_single
    vec_single = extract_ghost_condition_vector(g_single)
    assert bool(np.all(np.isfinite(vec_single)))

    # Isolated nodes mixed: N=12, E=1
    g_iso = GhostGraph(
        world_id="mostly_isolated",
        anchor_ids=np.arange(12, dtype=np.int64),
        source_ids=("b1", "b2"),
        adjacency_indices=np.array([[3, 9], [9, 3]], dtype=np.int64),
        edge_weights=np.array([0.5, 0.5], dtype=np.float64),
        null_baseline_mean=0.02,
        null_baseline_std=0.01,
        calibrated_alignment_score=0.1,
    )
    fp_iso = compute_ghost_fingerprint(g_iso, n_eigenvalues=6)
    assert fp_iso.n_connected_components == 11
    assert fp_iso.isolated_node_ratio == pytest.approx(10.0 / 12.0, abs=1e-12)
    assert fp_iso.all_nonzero_laplacian_spectrum == pytest.approx((2.0,), abs=1e-9)
    assert 0.0 < fp_iso.component_size_entropy <= 1.0
    assert fp_iso.betti_1 == 0
    assert GhostFingerprint.from_json(fp_iso.to_json()) == fp_iso
    vec_iso = extract_ghost_condition_vector(g_iso)
    assert bool(np.all(np.isfinite(vec_iso)))

    # Tiny positive edge weights produce a finite float32 condition vector; zero weights are rejected by GhostGraph.
    g_tiny_w = GhostGraph(
        world_id="tiny_w",
        anchor_ids=np.arange(4, dtype=np.int64),
        source_ids=("b1", "b2"),
        adjacency_indices=np.array([[0, 1], [1, 0], [1, 2], [2, 1]], dtype=np.int64),
        edge_weights=np.full(4, 1e-12, dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )
    vec_tiny_w = extract_ghost_condition_vector(g_tiny_w)
    assert vec_tiny_w.dtype == np.float32
    assert bool(np.all(np.isfinite(vec_tiny_w)))

    with pytest.raises(ValueError):
        GhostGraph(
            world_id="zero_w",
            anchor_ids=np.arange(4, dtype=np.int64),
            source_ids=("b1", "b2"),
            adjacency_indices=np.array([[0, 1], [1, 0], [1, 2], [2, 1]], dtype=np.int64),
            edge_weights=np.zeros(4, dtype=np.float64),
            null_baseline_mean=0.0,
            null_baseline_std=0.0,
            calibrated_alignment_score=0.0,
        )

    # Strict ValueError validation for GhostFingerprint & GhostConditionConfig.
    base_kwargs = fp_single.to_dict()
    for bad_field, bad_val in [
        ("betti_1", -1),
        ("betti_1", True),
        ("component_size_entropy", -0.1),
        ("component_size_entropy", 1.1),
        ("component_size_entropy", float("nan")),
        ("component_size_entropy", True),
        ("isolated_node_ratio", 1.5),
        ("transitivity", -0.01),
        ("degree_assortativity", 1.2),
        ("degree_assortativity", -1.2),
        ("cycle_rank_ratio", float("inf")),
        ("triangle_edge_ratio", 1.01),
        ("heat_kernel_trace", [0.0]),
        ("heat_kernel_trace", [1.5]),
        ("component_size_quantiles", [-0.1]),
        ("all_nonzero_laplacian_spectrum", [True]),
        ("all_nonzero_laplacian_spectrum", [float("nan")]),
    ]:
        bad_payload = dict(base_kwargs)
        bad_payload[bad_field] = bad_val
        with pytest.raises(ValueError):
            GhostFingerprint.from_dict(bad_payload)

    for bad_flag in (
        "include_lcc_spectrum",
        "include_all_nonzero_spectrum",
        "include_multicomponent_topology",
        "include_anchor_relative_features",
    ):
        with pytest.raises(ValueError):
            GhostConditionConfig(**{bad_flag: 1})  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            GhostConditionConfig.from_dict({bad_flag: "true"})
