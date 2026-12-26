"""Contract, invariance, quadrant separation, OFAT wiring, robustness, and R-1 bit-invariance tests for TwoAxisOODDetector."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from ghost.core.types import GhostGraph
from ghost.genesis.conditioning import (
    GhostConditionConfig,
    extract_ghost_condition_vector,
    extract_ghost_geodesic_vector,
    extract_ghost_topology_vector,
    ghost_condition_feature_names,
    ghost_geodesic_feature_names,
)
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.genesis.ood_detector import (
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    _axis2_robust_rms,
    _cauchy_effective_z,
)
from ghost.genesis.weight_diffusion import (
    ConditionalWeightDiffusion,
    WeightDiffusionConfig,
)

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
# Synthetic graph helpers (strictly domain-agnostic)
# ---------------------------------------------------------------------------


def _make_ring_knn_graph(
    n: int = 48,
    k_half: int = 3,
    *,
    seed: int = 0,
    noise_swaps: int = 0,
    world_id: str = "synth_ring",
    weight_scale: float = 1.0,
) -> GhostGraph:
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    for i in range(n):
        for offset in range(1, k_half + 1):
            edges.append((i, (i + offset) % n))
            edges.append((i, (i - offset) % n))
    edge_set = set(edges)
    for _ in range(noise_swaps):
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u != v and (u, v) not in edge_set:
            drop_idx = int(rng.integers(0, len(edges)))
            old = edges[drop_idx]
            edge_set.remove(old)
            edges[drop_idx] = (u, v)
            edge_set.add((u, v))
    adj = np.asarray(edges, dtype=np.int64)
    weights = rng.uniform(0.6, 1.0, size=adj.shape[0]).astype(np.float64) * float(weight_scale)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=5.0,
    )


def _make_clique_blocks_graph(
    n_blocks: int = 6,
    block_size: int = 8,
    *,
    seed: int = 0,
    world_id: str = "synth_cliques",
) -> GhostGraph:
    rng = np.random.default_rng(seed)
    n = n_blocks * block_size
    edges: list[tuple[int, int]] = []
    for b in range(n_blocks):
        base = b * block_size
        for i in range(block_size):
            for j in range(block_size):
                if i != j:
                    edges.append((base + i, base + j))
    # Sparse bridge between adjacent blocks.
    for b in range(n_blocks - 1):
        u = b * block_size
        v = (b + 1) * block_size
        edges.append((u, v))
        edges.append((v, u))
    adj = np.asarray(edges, dtype=np.int64)
    weights = rng.uniform(0.7, 1.0, size=adj.shape[0]).astype(np.float64)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=6.0,
    )


def _permute_ghost_graph(graph: GhostGraph, seed: int) -> GhostGraph:
    rng = np.random.default_rng(seed)
    n = graph.n_anchors
    perm = rng.permutation(n)
    adj = np.asarray(graph.adjacency_indices, dtype=np.int64)
    new_adj = np.stack([perm[adj[:, 0]], perm[adj[:, 1]]], axis=1)
    edge_order = rng.permutation(adj.shape[0])
    return GhostGraph(
        world_id=graph.world_id,
        anchor_ids=graph.anchor_ids,
        source_ids=graph.source_ids,
        adjacency_indices=new_adj[edge_order],
        edge_weights=np.asarray(graph.edge_weights, dtype=np.float64)[edge_order],
        null_baseline_mean=graph.null_baseline_mean,
        null_baseline_std=graph.null_baseline_std,
        calibrated_alignment_score=graph.calibrated_alignment_score,
    )


# ---------------------------------------------------------------------------
# 1. AST layer isolation & no bare assert
# ---------------------------------------------------------------------------


def test_ood_detector_ast_isolation_and_no_bare_assert() -> None:
    path = _REPO_ROOT / "src" / "ghost" / "genesis" / "ood_detector.py"
    assert not _has_bare_assert(path), "Bare assert found in ood_detector.py"
    imports = _collect_imported_modules(path)
    forbidden_prefixes = ("ghost.worlds", "scipy", "torch", "pickle")
    for mod in imports:
        for prefix in forbidden_prefixes:
            assert not (mod == prefix or mod.startswith(prefix + ".")), (
                f"Forbidden import {mod!r} in ood_detector.py"
            )


# ---------------------------------------------------------------------------
# 2. Pure topology helper & feature name alignment
# ---------------------------------------------------------------------------


def test_topology_vector_calibration_invariance_and_feature_names() -> None:
    g_base = _make_ring_knn_graph(n=36, k_half=3, seed=1)
    g_mod = GhostGraph(
        world_id=g_base.world_id,
        anchor_ids=g_base.anchor_ids,
        source_ids=g_base.source_ids,
        adjacency_indices=g_base.adjacency_indices,
        edge_weights=g_base.edge_weights,
        null_baseline_mean=0.9876,
        null_baseline_std=0.4321,
        calibrated_alignment_score=-999.5,
    )

    configs = [
        GhostConditionConfig(),
        GhostConditionConfig(n_eigs=4, include_lcc_spectrum=False),
        GhostConditionConfig(
            n_eigs=6,
            include_all_nonzero_spectrum=False,
            include_multicomponent_topology=False,
            include_anchor_relative_features=False,
        ),
    ]
    for cfg in configs:
        full_vec = extract_ghost_condition_vector(g_base, cfg)
        topo_base = extract_ghost_topology_vector(g_base, cfg)
        topo_mod = extract_ghost_topology_vector(g_mod, cfg)

        names_full = ghost_condition_feature_names(cfg, include_calibration=True)
        names_topo = ghost_condition_feature_names(cfg, include_calibration=False)

        assert len(names_full) == full_vec.shape[0]
        assert len(names_topo) == topo_base.shape[0]
        assert len(names_full) - len(names_topo) == 3
        assert len(set(names_full)) == len(names_full)

        # Bit-exact invariance to calibration score mutations.
        max_diff = float(np.max(np.abs(topo_base - topo_mod)))
        assert max_diff == 0.0
        assert np.array_equal(topo_base, full_vec[:-3])


# ---------------------------------------------------------------------------
# 3. Node-permutation invariance
# ---------------------------------------------------------------------------


def test_detector_node_permutation_invariance() -> None:
    atlas = [_make_ring_knn_graph(n=40, k_half=3, seed=i, noise_swaps=2) for i in range(6)]
    labels = ["ring"] * len(atlas)
    det = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=3, n_null_rewires=12, seed=7)).fit(
        atlas, cluster_labels=labels
    )

    g_orig = _make_ring_knn_graph(n=40, k_half=3, seed=99, noise_swaps=1)
    g_perm = _permute_ghost_graph(g_orig, seed=123)

    r1 = det.score(g_orig, seed=42)
    r2 = det.score(g_perm, seed=42)

    # Axis 1 is strictly node-permutation invariant (within float32 eigvalsh tolerance).
    assert np.isclose(r1.atlas_nearest_k_rms_dist, r2.atlas_nearest_k_rms_dist, atol=1e-5)
    assert np.isclose(r1.atlas_global_rms_norm, r2.atlas_global_rms_norm, atol=1e-5)
    assert r1.is_ood_atlas == r2.is_ood_atlas
    assert r1.closest_cluster == r2.closest_cluster
    assert r1.is_structured == r2.is_structured
    assert r1.quadrant == r2.quadrant


# ---------------------------------------------------------------------------
# 4. 2x2 Quadrant separation & AUROC
# ---------------------------------------------------------------------------


def test_two_axis_quadrant_separation_and_auroc() -> None:
    atlas = [_make_ring_knn_graph(n=48, k_half=3, seed=i, noise_swaps=3) for i in range(8)]
    labels = ["known_ring"] * len(atlas)
    det = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=15, seed=0)
    ).fit(atlas, cluster_labels=labels)

    known_holdout = [_make_ring_knn_graph(n=48, k_half=3, seed=100 + i, noise_swaps=3) for i in range(3)]
    unknown_frontier = [_make_clique_blocks_graph(n_blocks=6, block_size=8, seed=200 + i) for i in range(3)]
    broken_noise = [make_rewired_null_ghost(g, seed=300 + i, mode="degree_preserving") for i, g in enumerate(known_holdout)]

    res_known = det.score_batch(known_holdout, seed_offset=0)
    res_unknown = det.score_batch(unknown_frontier, seed_offset=1000)
    res_noise = det.score_batch(broken_noise, seed_offset=2000)

    for r in res_known:
        assert r.quadrant == "known_in_atlas", f"Expected known_in_atlas, got {r}"
    for r in res_unknown:
        assert r.quadrant == "unknown_frontier", f"Expected unknown_frontier, got {r}"
    for r in res_noise:
        assert r.quadrant == "broken_noise", f"Expected broken_noise, got {r}"

    auroc_axis1 = TwoAxisOODDetector.compute_auroc(
        [r.atlas_nearest_k_rms_dist for r in res_unknown],
        [r.atlas_nearest_k_rms_dist for r in res_known],
    )
    auroc_axis2 = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in res_unknown],
        [r.struct_z_score for r in res_noise],
    )
    assert auroc_axis1 == 1.0
    assert auroc_axis2 == 1.0

    # Tie handling and error validation for compute_auroc.
    assert np.isclose(TwoAxisOODDetector.compute_auroc([1.0, 2.0], [1.0, 2.0]), 0.5)
    with pytest.raises(ValueError):
        TwoAxisOODDetector.compute_auroc([], [1.0])
    with pytest.raises(ValueError):
        TwoAxisOODDetector.compute_auroc([float("nan")], [1.0])


# ---------------------------------------------------------------------------
# 5. OFAT wiring tests (P-5)
# ---------------------------------------------------------------------------


def test_ofat_config_wiring() -> None:
    atlas = [_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2 + i) for i in range(6)]
    probe = _make_clique_blocks_graph(n_blocks=6, block_size=6, seed=77)

    base_cfg = TwoAxisOODConfig(
        k_neighbors=2,
        n_null_rewires=8,
        atlas_threshold_sigma=2.0,
        struct_threshold_z=3.0,
        var_eps=1e-5,
        seed=5,
    )
    base_det = TwoAxisOODDetector(base_cfg).fit(atlas)
    base_res = base_det.score(probe, seed=5)

    # 1. k_neighbors
    det_k = TwoAxisOODDetector(TwoAxisOODConfig(**{**base_cfg.to_dict(), "k_neighbors": 5, "condition_config": base_cfg.condition_config})).fit(atlas)
    res_k = det_k.score(probe, seed=5)
    assert res_k.atlas_nearest_k_rms_dist != base_res.atlas_nearest_k_rms_dist

    # 2. n_null_rewires
    det_n = TwoAxisOODDetector(TwoAxisOODConfig(**{**base_cfg.to_dict(), "n_null_rewires": 16, "condition_config": base_cfg.condition_config})).fit(atlas)
    res_n = det_n.score(probe, seed=5)
    assert res_n.struct_empirical_p != base_res.struct_empirical_p or res_n.struct_z_score != base_res.struct_z_score

    # 3. atlas_threshold_sigma
    det_sig = TwoAxisOODDetector(TwoAxisOODConfig(**{**base_cfg.to_dict(), "atlas_threshold_sigma": 20.0, "condition_config": base_cfg.condition_config})).fit(atlas)
    assert det_sig.atlas_threshold > base_det.atlas_threshold

    # 4. struct_threshold_z
    det_sz = TwoAxisOODDetector(TwoAxisOODConfig(**{**base_cfg.to_dict(), "struct_threshold_z": 1e6, "condition_config": base_cfg.condition_config})).fit(atlas)
    res_sz = det_sz.score(probe, seed=5)
    assert res_sz.struct_threshold == 1e6
    assert res_sz.is_structured is False

    # 5. var_eps
    det_eps = TwoAxisOODDetector(TwoAxisOODConfig(**{**base_cfg.to_dict(), "var_eps": 10.0, "condition_config": base_cfg.condition_config})).fit(atlas)
    res_eps = det_eps.score(probe, seed=5)
    assert res_eps.n_active_topo_dims < base_res.n_active_topo_dims

    # 6. threshold_mode
    atlas_labeled = atlas + [_make_clique_blocks_graph(n_blocks=6, block_size=6, seed=20 + i) for i in range(4)]
    labels_labeled = ["c_ring"] * len(atlas) + ["c_clique"] * 4
    det_cr = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_cfg.to_dict(), "threshold_mode": "cluster_robust", "condition_config": base_cfg.condition_config})
    ).fit(atlas_labeled, cluster_labels=labels_labeled)
    det_gr = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_cfg.to_dict(), "threshold_mode": "global_robust", "condition_config": base_cfg.condition_config})
    ).fit(atlas_labeled, cluster_labels=labels_labeled)
    det_gl = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_cfg.to_dict(), "threshold_mode": "global_legacy", "condition_config": base_cfg.condition_config})
    ).fit(atlas_labeled, cluster_labels=labels_labeled)
    res_cr = det_cr.score(probe, seed=5)
    res_gr = det_gr.score(probe, seed=5)
    res_gl = det_gl.score(probe, seed=5)
    assert res_cr.atlas_ood_ratio != res_gr.atlas_ood_ratio or res_cr.atlas_threshold != res_gr.atlas_threshold
    assert det_gr.atlas_threshold != det_gl.atlas_threshold
    assert res_cr.is_ood_atlas == (res_cr.atlas_ood_ratio > 1.0)
    assert res_gr.is_ood_atlas == (res_gr.atlas_ood_ratio > 1.0)
    assert res_gl.is_ood_atlas == (res_gl.atlas_ood_ratio > 1.0)

    # 7. rel_scale_floor
    tight_atlas = [_make_ring_knn_graph(n=36, k_half=3, seed=100 + i, noise_swaps=1) for i in range(6)]
    det_rsf_low = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_cfg.to_dict(), "threshold_mode": "global_robust", "rel_scale_floor": 0.05, "condition_config": base_cfg.condition_config})
    ).fit(tight_atlas)
    det_rsf_high = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_cfg.to_dict(), "threshold_mode": "global_robust", "rel_scale_floor": 0.80, "condition_config": base_cfg.condition_config})
    ).fit(tight_atlas)
    assert det_rsf_high.atlas_threshold > det_rsf_low.atlas_threshold

    # 8. Strict config validation
    with pytest.raises(ValueError, match="n_null_rewires"):
        TwoAxisOODConfig(n_null_rewires=2)
    with pytest.raises(ValueError, match="threshold_mode"):
        TwoAxisOODConfig(threshold_mode="unknown_mode")
    with pytest.raises(ValueError, match="rel_scale_floor"):
        TwoAxisOODConfig(rel_scale_floor=0.0)


# ---------------------------------------------------------------------------
# 5b. Single-outlier robustness (Axis 1)
# ---------------------------------------------------------------------------


def test_axis1_single_outlier_robustness() -> None:
    clean_ring = [_make_ring_knn_graph(n=48, k_half=3, seed=i, noise_swaps=2) for i in range(7)]
    # Inject a single extreme outlier with an isolated node (mimicking 1-node fragmentation).
    base_g = _make_ring_knn_graph(n=48, k_half=3, seed=99, noise_swaps=2)
    mask_keep = (base_g.adjacency_indices[:, 0] != 0) & (base_g.adjacency_indices[:, 1] != 0)
    outlier_g = GhostGraph(
        world_id="synth_ring_outlier",
        anchor_ids=base_g.anchor_ids,
        source_ids=base_g.source_ids,
        adjacency_indices=base_g.adjacency_indices[mask_keep],
        edge_weights=base_g.edge_weights[mask_keep],
        null_baseline_mean=base_g.null_baseline_mean,
        null_baseline_std=base_g.null_baseline_std,
        calibrated_alignment_score=base_g.calibrated_alignment_score,
    )
    atlas = clean_ring + [outlier_g]
    labels = ["known_ring"] * len(atlas)

    # Moderately different unknown topology (ring with k_half=5 instead of 3).
    unknown_probe = _make_ring_knn_graph(n=48, k_half=5, seed=500, noise_swaps=2)
    known_holdout = _make_ring_knn_graph(n=48, k_half=3, seed=501, noise_swaps=2)

    det_cr = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=8, threshold_mode="cluster_robust", seed=0)
    ).fit(atlas, cluster_labels=labels)
    det_gr = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=8, threshold_mode="global_robust", seed=0)
    ).fit(atlas, cluster_labels=labels)
    det_gl = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=8, threshold_mode="global_legacy", seed=0)
    ).fit(atlas, cluster_labels=labels)

    # Legacy threshold is inflated by the single outlier; robust modes stay tight.
    assert det_gl.atlas_threshold > det_gr.atlas_threshold * 1.5
    assert det_gl.atlas_threshold > det_cr.per_cluster_thresholds["known_ring"] * 1.5

    r_cr_unk = det_cr.score(unknown_probe, seed=11)
    r_gr_unk = det_gr.score(unknown_probe, seed=11)
    r_cr_ho = det_cr.score(known_holdout, seed=12)
    r_gr_ho = det_gr.score(known_holdout, seed=12)

    assert r_cr_unk.is_ood_atlas is True and r_cr_unk.atlas_ood_ratio > 1.0
    assert r_gr_unk.is_ood_atlas is True and r_gr_unk.atlas_ood_ratio > 1.0
    assert r_cr_ho.is_ood_atlas is False and r_cr_ho.atlas_ood_ratio <= 1.0
    assert r_gr_ho.is_ood_atlas is False and r_gr_ho.atlas_ood_ratio <= 1.0


# ---------------------------------------------------------------------------
# 5c. Heteroscedastic multi-cluster calibration (Axis 1)
# ---------------------------------------------------------------------------


def test_axis1_heteroscedastic_multi_cluster() -> None:
    # Tight cluster A: identical k_half=3 rings with minimal variation.
    tight_a = [_make_ring_knn_graph(n=48, k_half=3, seed=10 + i, noise_swaps=0) for i in range(6)]
    # Wide cluster B: clique-block graphs with heterogeneous noise swaps.
    wide_b = [
        _make_ring_knn_graph(n=48, k_half=6, seed=50 + i, noise_swaps=5 + 25 * i)
        for i in range(6)
    ]
    atlas = tight_a + wide_b
    labels = ["tight_a"] * len(tight_a) + ["wide_b"] * len(wide_b)

    det_cr = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=8, threshold_mode="cluster_robust", seed=0)
    ).fit(atlas, cluster_labels=labels)

    assert det_cr.per_cluster_thresholds["tight_a"] < det_cr.per_cluster_thresholds["wide_b"]

    # Unknown graph moderately perturbed from tight_a (k_half=4 ring): OOD under cluster_robust.
    near_tight_unknown = _make_ring_knn_graph(n=48, k_half=4, seed=900, noise_swaps=0)
    # Holdout from wide_b: In-Atlas under cluster_robust.
    wide_holdout = _make_ring_knn_graph(n=48, k_half=6, seed=901, noise_swaps=40)

    r_unk = det_cr.score(near_tight_unknown, seed=21)
    r_ho_b = det_cr.score(wide_holdout, seed=22)

    assert r_unk.is_ood_atlas is True
    assert r_unk.atlas_ood_ratio > 1.0
    assert r_ho_b.is_ood_atlas is False
    assert r_ho_b.atlas_ood_ratio <= 1.0
    assert r_ho_b.closest_cluster == "wide_b"


# ---------------------------------------------------------------------------
# 5d. Axis 2 unbiased LOO false-positive rate
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_axis2_unbiased_loo_low_false_positive_rate() -> None:
    atlas = [_make_ring_knn_graph(n=48, k_half=3, seed=i, noise_swaps=2) for i in range(6)]
    det = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=3, n_null_rewires=25, struct_threshold_z=3.0, seed=0)
    ).fit(atlas, cluster_labels=["ring"] * len(atlas))

    # 12 pure degree-preserving Rewired Null graphs.
    base_ring = _make_ring_knn_graph(n=48, k_half=3, seed=77, noise_swaps=2)
    base_clique = _make_clique_blocks_graph(n_blocks=6, block_size=8, seed=88)
    null_graphs = [
        make_rewired_null_ghost(
            base_ring if i < 6 else base_clique,
            seed=1000 + i,
            mode="degree_preserving",
        )
        for i in range(12)
    ]
    null_results = det.score_batch(null_graphs, seed_offset=3000)
    n_false_positives = sum(1 for r in null_results if r.is_structured)
    assert n_false_positives <= 1, (
        f"Too many Axis 2 false positives on pure rewired nulls: {n_false_positives}/12 "
        f"(z={[round(r.struct_z_score, 2) for r in null_results]})"
    )

    # Genuine structured graphs must overwhelmingly be is_structured=True.
    struct_graphs = [
        _make_ring_knn_graph(n=48, k_half=3, seed=200 + i, noise_swaps=2) for i in range(3)
    ] + [
        _make_clique_blocks_graph(n_blocks=6, block_size=8, seed=300 + i) for i in range(3)
    ]
    struct_results = det.score_batch(struct_graphs, seed_offset=6000)
    for r in struct_results:
        assert r.is_structured is True
        assert r.struct_z_score > 10.0


# ---------------------------------------------------------------------------
# 6. Extreme-scale numerical robustness (P-5)
# ---------------------------------------------------------------------------


def test_extreme_scale_and_degenerate_graphs_no_nan_inf() -> None:
    atlas = [_make_ring_knn_graph(n=30, k_half=2, seed=i, noise_swaps=1) for i in range(4)]
    det = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6, seed=0)).fit(atlas)

    # Tiny and huge edge weights.
    g_tiny = _make_ring_knn_graph(n=30, k_half=2, seed=10, weight_scale=1e-4)
    g_huge = _make_ring_knn_graph(n=30, k_half=2, seed=11, weight_scale=1e4)

    # Sparse multi-component graph with isolated nodes.
    adj_sparse = np.array([[0, 1], [1, 0], [5, 6], [6, 5]], dtype=np.int64)
    g_sparse = GhostGraph(
        world_id="sparse_isolated",
        anchor_ids=np.arange(30, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=adj_sparse,
        edge_weights=np.array([1e-4, 1e4, 0.5, 0.5], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )

    for g in (g_tiny, g_huge, g_sparse):
        res = det.score(g, seed=3)
        payload = res.to_dict()
        # Strict JSON serialization with allow_nan=False verifies zero NaN/Inf.
        serialized = json.dumps(payload, allow_nan=False)
        assert len(serialized) > 0


# ---------------------------------------------------------------------------
# 7. Serialization roundtrip exact match
# ---------------------------------------------------------------------------


def test_detector_json_roundtrip_exact_match() -> None:
    atlas = [_make_ring_knn_graph(n=32, k_half=2, seed=i, noise_swaps=2) for i in range(5)]
    labels = ["c_a", "c_a", "c_b", "c_b", "c_b"]
    det = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=8, seed=13)).fit(
        atlas, cluster_labels=labels
    )

    raw_json = det.to_json()
    restored = TwoAxisOODDetector.from_json(raw_json)

    assert restored.loo_stats == det.loo_stats
    assert dict(restored.per_cluster_thresholds) == dict(det.per_cluster_thresholds)

    probe = _make_clique_blocks_graph(n_blocks=4, block_size=8, seed=55)
    r1 = det.score(probe, seed=21)
    r2 = restored.score(probe, seed=21)

    assert r1.to_dict() == r2.to_dict()

    # Backward compatibility with legacy JSON payloads missing R2-A.2 fields.
    legacy_payload = det.to_dict()
    legacy_payload.pop("per_cluster_thresholds", None)
    legacy_payload.pop("loo_median", None)
    legacy_payload.pop("loo_mad_std", None)
    legacy_payload["config"].pop("threshold_mode", None)
    legacy_payload["config"].pop("rel_scale_floor", None)
    legacy_restored = TwoAxisOODDetector.from_dict(legacy_payload)
    r_legacy = legacy_restored.score(probe, seed=21)
    assert np.isfinite(r_legacy.atlas_ood_ratio)
    assert r_legacy.is_ood_atlas == (r_legacy.atlas_ood_ratio > 1.0)


# ---------------------------------------------------------------------------
# 8. R-1 ConditionalWeightDiffusion in-domain bit-invariance (P-3)
# ---------------------------------------------------------------------------


def test_r1_weight_diffusion_in_domain_bit_invariance() -> None:
    graphs = [_make_ring_knn_graph(n=24, k_half=2, seed=i, noise_swaps=1) for i in range(6)]
    rng = np.random.default_rng(1234)
    weights = rng.standard_normal((len(graphs), 32)).astype(np.float32)

    cfg = WeightDiffusionConfig(
        latent_dim=4,
        hidden_dim=16,
        n_blocks=1,
        diffusion_steps=6,
        epochs=10,
        batch_size=3,
        seed=0,
    )
    model_a = ConditionalWeightDiffusion(cfg)
    model_b = ConditionalWeightDiffusion(cfg)
    model_a.fit(weights, graphs)
    model_b.fit(weights, graphs)

    # Existing extract_ghost_condition_vector remains exact & deterministic.
    c1 = extract_ghost_condition_vector(graphs[0], cfg.condition_config)
    c2 = extract_ghost_condition_vector(graphs[0], cfg.condition_config)
    assert np.array_equal(c1, c2)

    # Sampled weights and OOD diagnostics match bit-for-bit (Delta == 0.0).
    w_a = model_a.sample_weights(graphs[0], seed=99)
    w_b = model_b.sample_weights(graphs[0], seed=99)
    assert float(np.max(np.abs(w_a - w_b))) == 0.0

    diag_a = model_a.compute_condition_ood_diagnostics(graphs[0])
    diag_b = model_b.compute_condition_ood_diagnostics(graphs[0])
    assert diag_a == diag_b


# ---------------------------------------------------------------------------
# 9. 15D Global Geodesic Features: permutation invariance, names, degeneracy
# ---------------------------------------------------------------------------


def _make_grid_torus_graph(rows: int = 6, cols: int = 8, *, seed: int = 0) -> GhostGraph:
    """2D torus lattice (4-regular, short diameter, uniform eccentricity)."""
    rng = np.random.default_rng(seed)
    n = rows * cols
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                v = ((r + dr) % rows) * cols + ((c + dc) % cols)
                if u != v:
                    edges.append((u, v))
    adj = np.asarray(edges, dtype=np.int64)
    weights = rng.uniform(0.7, 1.0, size=adj.shape[0]).astype(np.float64)
    return GhostGraph(
        world_id="synth_torus",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=5.0,
    )


def _make_long_ladder_graph(length: int = 24, *, seed: int = 0) -> GhostGraph:
    """2xL ladder strip with diagonal chords (approx 4-regular, long diameter, tree-like eccentricity)."""
    rng = np.random.default_rng(seed)
    n = 2 * length
    edges_set: set[tuple[int, int]] = set()
    for i in range(length):
        a, b = 2 * i, 2 * i + 1
        edges_set.add((a, b))
        edges_set.add((b, a))
        if i + 1 < length:
            na, nb = 2 * (i + 1), 2 * (i + 1) + 1
            for u, v in ((a, na), (b, nb), (a, nb)):
                edges_set.add((u, v))
                edges_set.add((v, u))
    adj = np.asarray(sorted(edges_set), dtype=np.int64)
    weights = rng.uniform(0.7, 1.0, size=adj.shape[0]).astype(np.float64)
    return GhostGraph(
        world_id="synth_ladder",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=5.0,
    )


def test_geodesic_features_permutation_invariance_names_and_degeneracy() -> None:
    # AST isolation check on conditioning.py as well.
    cond_path = _REPO_ROOT / "src" / "ghost" / "genesis" / "conditioning.py"
    cond_imports = _collect_imported_modules(cond_path)
    for mod in cond_imports:
        for prefix in ("ghost.worlds", "scipy", "torch", "pickle"):
            assert not (mod == prefix or mod.startswith(prefix + ".")), (
                f"Forbidden import {mod!r} in conditioning.py"
            )

    names = ghost_geodesic_feature_names()
    assert len(names) == 15
    assert len(set(names)) == 15

    # (a) Asymmetric connected graph with varied degrees.
    g_asym = _make_ring_knn_graph(n=36, k_half=2, seed=11, noise_swaps=15)
    # (b) Multi-component graph with TWO tied maximal components of different internal structure.
    edges_tied: list[tuple[int, int]] = []
    # Component 1: path of 8 nodes (0..7)
    for i in range(7):
        edges_tied.extend([(i, i + 1), (i + 1, i)])
    # Component 2: cycle of 8 nodes (8..15) with chords
    for i in range(8):
        u = 8 + i
        v = 8 + ((i + 1) % 8)
        w = 8 + ((i + 2) % 8)
        edges_tied.extend([(u, v), (v, u), (u, w), (w, u)])
    # Small 3-node component (16..18) + isolated nodes (19..23)
    edges_tied.extend([(16, 17), (17, 16), (17, 18), (18, 17)])
    adj_tied = np.asarray(sorted(set(edges_tied)), dtype=np.int64)
    g_tied = GhostGraph(
        world_id="synth_tied_cc",
        anchor_ids=np.arange(24, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=adj_tied,
        edge_weights=np.ones(adj_tied.shape[0], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )

    for g in (g_asym, g_tied):
        v_orig = extract_ghost_geodesic_vector(g)
        assert v_orig.dtype == np.float32
        assert v_orig.shape == (15,)
        assert bool(np.all(np.isfinite(v_orig)))
        for p_seed in (1, 7, 42):
            g_perm = _permute_ghost_graph(g, seed=p_seed)
            v_perm = extract_ghost_geodesic_vector(g_perm)
            max_diff = float(np.max(np.abs(v_orig - v_perm)))
            assert max_diff <= 1e-6, f"Geodesic permutation diff {max_diff} > 1e-6"

    # (c) Degenerate graph with only a single edge and mostly isolated nodes.
    g_tiny_edge = GhostGraph(
        world_id="synth_single_edge",
        anchor_ids=np.arange(10, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=np.array([[2, 5], [5, 2]], dtype=np.int64),
        edge_weights=np.array([1.0, 1.0], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )
    v_tiny = extract_ghost_geodesic_vector(g_tiny_edge)
    assert v_tiny.shape == (15,)
    assert bool(np.all(np.isfinite(v_tiny)))


# ---------------------------------------------------------------------------
# 10. Edge-weight invariance (mechanical proof of false-OOD elimination)
# ---------------------------------------------------------------------------


def _with_mutated_edge_weights(graph: GhostGraph, new_weights: np.ndarray) -> GhostGraph:
    return GhostGraph(
        world_id=graph.world_id,
        anchor_ids=graph.anchor_ids,
        source_ids=graph.source_ids,
        adjacency_indices=graph.adjacency_indices,
        edge_weights=np.asarray(new_weights, dtype=np.float64),
        null_baseline_mean=graph.null_baseline_mean,
        null_baseline_std=graph.null_baseline_std,
        calibrated_alignment_score=graph.calibrated_alignment_score,
    )


def test_edge_weight_invariance_and_include_edge_weights_option() -> None:
    g_base = _make_ring_knn_graph(n=36, k_half=3, seed=5, noise_swaps=2)
    n_edges = g_base.n_edges
    w_ones = np.ones(n_edges, dtype=np.float64)
    w_mixed = np.where(np.arange(n_edges) % 2 == 0, 0.67, 1.0).astype(np.float64)
    rng = np.random.default_rng(77)
    w_rand = rng.uniform(0.1, 10.0, size=n_edges).astype(np.float64)

    g_ones = _with_mutated_edge_weights(g_base, w_ones)
    g_mixed = _with_mutated_edge_weights(g_base, w_mixed)
    g_rand = _with_mutated_edge_weights(g_base, w_rand)

    # Verify strict 1-to-1 alignment between names and topology vector with/without edge weights.
    for cfg in (
        GhostConditionConfig(),
        GhostConditionConfig(n_eigs=4, include_lcc_spectrum=False),
        GhostConditionConfig(
            n_eigs=5,
            include_all_nonzero_spectrum=False,
            include_multicomponent_topology=False,
            include_anchor_relative_features=False,
        ),
    ):
        names_with = ghost_condition_feature_names(cfg, include_calibration=False, include_edge_weights=True)
        names_no = ghost_condition_feature_names(cfg, include_calibration=False, include_edge_weights=False)
        assert len(names_with) - len(names_no) == 6
        assert all(not n.startswith("ew_") for n in names_no)

        v_with_1 = extract_ghost_topology_vector(g_ones, cfg, include_edge_weights=True)
        v_with_2 = extract_ghost_topology_vector(g_mixed, cfg, include_edge_weights=True)
        v_no_1 = extract_ghost_topology_vector(g_ones, cfg, include_edge_weights=False)
        v_no_2 = extract_ghost_topology_vector(g_mixed, cfg, include_edge_weights=False)
        v_no_3 = extract_ghost_topology_vector(g_rand, cfg, include_edge_weights=False)

        assert v_with_1.shape == (len(names_with),)
        assert v_no_1.shape == (len(names_no),)
        # Non-ew entries match bit-for-bit with full topology vector.
        keep_idx = [i for i, n in enumerate(names_with) if not n.startswith("ew_")]
        assert np.array_equal(v_no_1, v_with_1[keep_idx])
        assert np.array_equal(v_no_2, v_with_2[keep_idx])
        # Zero diff across edge-weight mutations when include_edge_weights=False.
        assert float(np.max(np.abs(v_no_1 - v_no_2))) == 0.0
        assert float(np.max(np.abs(v_no_1 - v_no_3))) == 0.0
        # Edge-weight mutation DOES change vector when include_edge_weights=True.
        assert float(np.max(np.abs(v_with_1 - v_with_2))) > 0.0

    # End-to-end detector bit-exact invariance (Axis 1 & Axis 2) when include_edge_weights=False.
    atlas = [
        _with_mutated_edge_weights(
            _make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2),
            np.ones(_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2).n_edges),
        )
        for i in range(6)
    ]
    det_no_ew = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=10,
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=42,
        )
    ).fit(atlas, cluster_labels=["ring"] * len(atlas))

    r_ones = det_no_ew.score(g_ones, seed=19)
    r_mixed = det_no_ew.score(g_mixed, seed=19)
    r_rand = det_no_ew.score(g_rand, seed=19)

    assert r_ones.to_dict() == r_mixed.to_dict()
    assert r_ones.to_dict() == r_rand.to_dict()

    # Contrast: include_edge_weights=True reacts to edge-weight mutation (OFAT).
    det_with_ew = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=10,
            include_edge_weights=True,
            include_geodesic_block=False,
            block_aggregation="concat_rms",
            seed=42,
        )
    ).fit(atlas, cluster_labels=["ring"] * len(atlas))
    rw_ones = det_with_ew.score(g_ones, seed=19)
    rw_mixed = det_with_ew.score(g_mixed, seed=19)
    assert rw_ones.atlas_ood_ratio != rw_mixed.atlas_ood_ratio


# ---------------------------------------------------------------------------
# 11. Two-block local vs global geodesic separation
# ---------------------------------------------------------------------------


def test_two_block_global_geodesic_separation() -> None:
    # Atlas: 2D torus graphs (4-regular, short diameter, uniform eccentricity).
    atlas = [_make_grid_torus_graph(rows=6, cols=8, seed=i) for i in range(6)]
    # Perturb slightly so atlas has non-zero variance.
    atlas_varied: list[GhostGraph] = []
    for i, g in enumerate(atlas):
        rng = np.random.default_rng(100 + i)
        adj = g.adjacency_indices.copy()
        if i > 0:
            # Drop 1 undirected edge to create mild realistic intra-atlas spread.
            u_drop, v_drop = int(adj[i, 0]), int(adj[i, 1])
            mask = ~(((adj[:, 0] == u_drop) & (adj[:, 1] == v_drop)) | ((adj[:, 0] == v_drop) & (adj[:, 1] == u_drop)))
            adj = adj[mask]
        atlas_varied.append(
            GhostGraph(
                world_id=g.world_id,
                anchor_ids=g.anchor_ids,
                source_ids=g.source_ids,
                adjacency_indices=adj,
                edge_weights=np.ones(adj.shape[0], dtype=np.float64),
                null_baseline_mean=0.1,
                null_baseline_std=0.02,
                calibrated_alignment_score=5.0,
            )
        )

    det = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=10,
            threshold_mode="cluster_robust",
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=42,
        )
    ).fit(atlas_varied, cluster_labels=["torus"] * len(atlas_varied))

    # Probe: long ladder graph (same N=48, similar degree ~4, much larger diameter & eccentricity spread).
    probe_ladder = _make_long_ladder_graph(length=24, seed=7)
    res = det.score(probe_ladder, seed=11)

    assert res.is_ood_atlas is True
    assert res.geodesic_block_ood_ratio is not None
    assert res.geodesic_block_ood_ratio > 1.0
    assert res.atlas_ood_ratio == max(res.local_block_ood_ratio, res.geodesic_block_ood_ratio)
    assert res.dominant_atlas_block in ("global_geodesic", "local_spectral")
    if res.geodesic_block_ood_ratio > res.local_block_ood_ratio:
        assert res.dominant_atlas_block == "global_geodesic"
        assert res.top_atlas_drivers[0][0].startswith("geo_")


# ---------------------------------------------------------------------------
# 12. OFAT wiring for R2-A.3 parameters & legacy R2-A / R2-A.2 JSON compat
# ---------------------------------------------------------------------------


def test_ofat_r2a3_parameters_validation_and_legacy_json_compat() -> None:
    atlas = [_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2 + i) for i in range(6)]
    labels = ["ring"] * len(atlas)
    probe = _make_long_ladder_graph(length=18, seed=33)

    # 1. include_geodesic_block OFAT
    det_no_geo = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            include_edge_weights=False,
            include_geodesic_block=False,
            block_aggregation="concat_rms",
            seed=5,
        )
    ).fit(atlas, cluster_labels=labels)
    det_concat_geo = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="concat_rms",
            seed=5,
        )
    ).fit(atlas, cluster_labels=labels)
    det_max_block = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=5,
        )
    ).fit(atlas, cluster_labels=labels)

    r_no_geo = det_no_geo.score(probe, seed=5)
    r_concat = det_concat_geo.score(probe, seed=5)
    r_max = det_max_block.score(probe, seed=5)

    assert r_no_geo.geodesic_block_ood_ratio is None
    assert r_no_geo.dominant_atlas_block == "local_spectral"
    assert r_concat.geodesic_block_ood_ratio is None
    assert r_concat.dominant_atlas_block == "concat_all"
    assert r_max.geodesic_block_ood_ratio is not None
    assert r_no_geo.atlas_ood_ratio != r_concat.atlas_ood_ratio
    assert r_concat.atlas_ood_ratio != r_max.atlas_ood_ratio

    # 2. Strict validation errors
    with pytest.raises(ValueError, match="block_aggregation"):
        TwoAxisOODConfig(block_aggregation="invalid")
    with pytest.raises(ValueError, match="include_edge_weights"):
        TwoAxisOODConfig(include_edge_weights="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_geodesic_block"):
        TwoAxisOODConfig(include_geodesic_block=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_edge_weights"):
        extract_ghost_topology_vector(probe, include_edge_weights="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_edge_weights"):
        ghost_condition_feature_names(include_edge_weights=1)  # type: ignore[arg-type]

    # 3. Two-block JSON roundtrip exact match
    restored_max = TwoAxisOODDetector.from_json(det_max_block.to_json())
    assert restored_max.loo_stats == det_max_block.loo_stats
    assert restored_max.geo_loo_stats == det_max_block.geo_loo_stats
    assert dict(restored_max.geo_per_cluster_thresholds or {}) == dict(
        det_max_block.geo_per_cluster_thresholds or {}
    )
    assert restored_max.score(probe, seed=5).to_dict() == r_max.to_dict()

    # 4. Legacy R2-A / R2-A.2 JSON (72D, lacking new keys & geo_* fields)
    det_legacy_72d = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            include_edge_weights=True,
            include_geodesic_block=False,
            block_aggregation="concat_rms",
            seed=5,
        )
    ).fit(atlas, cluster_labels=labels)
    r_orig_72d = det_legacy_72d.score(probe, seed=5)
    old_payload = det_legacy_72d.to_dict()
    for k in ("include_edge_weights", "include_geodesic_block", "block_aggregation"):
        old_payload["config"].pop(k, None)
    for k in list(old_payload.keys()):
        if k.startswith("geo_"):
            old_payload.pop(k, None)
    restored_old = TwoAxisOODDetector.from_json(json.dumps(old_payload, allow_nan=False))
    assert restored_old.config.include_edge_weights is True
    assert restored_old.config.include_geodesic_block is False
    assert restored_old.config.block_aggregation == "concat_rms"
    assert restored_old.score(probe, seed=5).to_dict() == r_orig_72d.to_dict()


# ---------------------------------------------------------------------------
# 13. U2.5-A: Axis 1 / Axis 2 Separation API, Determinism & Timing (U25A-G1)
# ---------------------------------------------------------------------------


def test_u25a_axis1_axis2_split_api_exact_match_and_timing() -> None:
    import ghost.genesis as genesis_pkg
    from ghost.genesis import Axis1OODResult, Axis2StructResult

    assert "Axis1OODResult" in genesis_pkg.__all__
    assert "Axis2StructResult" in genesis_pkg.__all__

    atlas = [_make_ring_knn_graph(n=48, k_half=3, seed=i, noise_swaps=2) for i in range(6)]
    atlas += [_make_clique_blocks_graph(n_blocks=6, block_size=8, seed=20 + i) for i in range(4)]
    labels = ["c_ring"] * 6 + ["c_clique"] * 4
    cfg = TwoAxisOODConfig(k_neighbors=2, n_null_rewires=10, seed=17)

    # Unfitted detector: score_axis1 and score raise RuntimeError, score_axis2 succeeds.
    unfitted = TwoAxisOODDetector(cfg)
    probe = _make_long_ladder_graph(length=24, seed=91)
    with pytest.raises(RuntimeError):
        unfitted.score_axis1(probe)
    with pytest.raises(RuntimeError):
        unfitted.score(probe, seed=31)
    a2_unfitted = unfitted.score_axis2(probe, seed=31)
    assert isinstance(a2_unfitted, Axis2StructResult)

    # Fitted detector: exact 0.0 diff between score() and score_axis1() + score_axis2().
    det = TwoAxisOODDetector(cfg).fit(atlas, cluster_labels=labels)
    a1 = det.score_axis1(probe)
    a2 = det.score_axis2(probe, seed=31)
    full = det.score(probe, seed=31)
    full_repeat = det.score(probe, seed=31)

    assert isinstance(a1, Axis1OODResult)
    assert isinstance(a2, Axis2StructResult)
    assert a2_unfitted.to_dict() == a2.to_dict()

    # Every Axis 1 and Axis 2 field in score() matches separated calls with max_abs_diff == 0.0.
    d_full = full.to_dict()
    for k, v in a1.to_dict().items():
        assert d_full[k] == v, f"Mismatch on Axis 1 field {k!r}: {d_full[k]!r} != {v!r}"
    for k, v in a2.to_dict().items():
        assert d_full[k] == v, f"Mismatch on Axis 2 field {k!r}: {d_full[k]!r} != {v!r}"

    # Default to_dict(include_timing=False) is strictly deterministic and omits latency keys.
    assert full.to_dict() == full_repeat.to_dict()
    assert "axis1_latency_ms" not in a1.to_dict()
    assert "axis2_latency_ms" not in a2.to_dict()
    assert "axis1_latency_ms" not in d_full
    assert "axis2_latency_ms" not in d_full
    assert "total_latency_ms" not in d_full

    # include_timing=True reports finite non-negative latencies.
    a1_t = a1.to_dict(include_timing=True)
    a2_t = a2.to_dict(include_timing=True)
    full_t = full.to_dict(include_timing=True)
    assert np.isfinite(a1_t["axis1_latency_ms"]) and a1_t["axis1_latency_ms"] >= 0.0
    assert np.isfinite(a2_t["axis2_latency_ms"]) and a2_t["axis2_latency_ms"] >= 0.0
    assert np.isfinite(full_t["axis1_latency_ms"]) and full_t["axis1_latency_ms"] >= 0.0
    assert np.isfinite(full_t["axis2_latency_ms"]) and full_t["axis2_latency_ms"] >= 0.0
    assert np.isfinite(full_t["total_latency_ms"]) and full_t["total_latency_ms"] >= 0.0

    # score_axis1_batch exact match and validation.
    probes = [probe, _make_ring_knn_graph(n=48, k_half=3, seed=201, noise_swaps=2)]
    batch_res = det.score_axis1_batch(probes)
    assert len(batch_res) == 2
    for br, g in zip(batch_res, probes):
        assert br.to_dict() == det.score_axis1(g).to_dict()
    with pytest.raises(ValueError):
        det.score_axis1_batch([])


def test_u25a_axis1_speedup_n160() -> None:
    atlas = [_make_ring_knn_graph(n=160, k_half=4, seed=i, noise_swaps=4) for i in range(4)]
    det = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=2, n_null_rewires=25, seed=0)
    ).fit(atlas, cluster_labels=["ring"] * len(atlas))
    probe = _make_ring_knn_graph(n=160, k_half=4, seed=99, noise_swaps=4)

    # Warm up once, then measure.
    _ = det.score_axis1(probe)
    a1 = det.score_axis1(probe)
    full = det.score(probe, seed=7)
    assert a1.axis1_latency_ms > 0.0
    assert full.total_latency_ms > 0.0
    speedup = full.total_latency_ms / a1.axis1_latency_ms
    assert speedup >= 10.0, (
        f"Expected >= 10x Axis 1 speedup at N=160, got {speedup:.2f}x "
        f"(axis1={a1.axis1_latency_ms:.2f}ms, full={full.total_latency_ms:.2f}ms)"
    )


# ---------------------------------------------------------------------------
# 14. U2.5-A: Cluster-Independent Scaling, Zero Drift & add_cluster (U25A-G2)
# ---------------------------------------------------------------------------


def test_u25a_cluster_independent_zero_drift_and_add_cluster() -> None:
    c_a = [_make_ring_knn_graph(n=48, k_half=3, seed=10 + i, noise_swaps=2) for i in range(5)]
    c_b = [_make_clique_blocks_graph(n_blocks=6, block_size=8, seed=20 + i) for i in range(5)]
    c_c = [_make_grid_torus_graph(rows=6, cols=8, seed=30 + i) for i in range(5)]
    # Add tiny edge perturbation to torus so c_c has non-zero intra-cluster spread.
    c_c_varied: list[GhostGraph] = []
    for i, g in enumerate(c_c):
        adj = g.adjacency_indices.copy()
        if i > 0:
            u_d, v_d = int(adj[2 * i, 0]), int(adj[2 * i, 1])
            keep = ~(((adj[:, 0] == u_d) & (adj[:, 1] == v_d)) | ((adj[:, 0] == v_d) & (adj[:, 1] == u_d)))
            adj = adj[keep]
        c_c_varied.append(
            GhostGraph(
                world_id=g.world_id,
                anchor_ids=g.anchor_ids,
                source_ids=g.source_ids,
                adjacency_indices=adj,
                edge_weights=np.ones(adj.shape[0], dtype=np.float64),
                null_baseline_mean=0.1,
                null_baseline_std=0.02,
                calibrated_alignment_score=5.0,
            )
        )

    probes_existing = [
        _make_ring_knn_graph(n=48, k_half=3, seed=500, noise_swaps=2),
        _make_clique_blocks_graph(n_blocks=6, block_size=8, seed=501),
    ]
    probe_new = _make_grid_torus_graph(rows=6, cols=8, seed=502)
    probe_ood = _make_long_ladder_graph(length=24, seed=503)

    for two_block in (True, False):
        cfg = TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            threshold_mode="cluster_robust",
            scaling_mode="cluster_independent",
            cluster_scale_rel_floor=0.15,
            cluster_scale_abs_floor=0.05,
            include_edge_weights=False,
            include_geodesic_block=two_block,
            block_aggregation="max_block" if two_block else "concat_rms",
            seed=42,
        )
        det_ab = TwoAxisOODDetector(cfg).fit(
            c_a + c_b, cluster_labels=["c_a"] * len(c_a) + ["c_b"] * len(c_b)
        )
        before_res = [det_ab.score_axis1(p) for p in probes_existing]
        before_thresh = dict(det_ab.per_cluster_thresholds)
        before_geo_thresh = (
            dict(det_ab.geo_per_cluster_thresholds)
            if det_ab.geo_per_cluster_thresholds is not None
            else None
        )

        # Incrementally add c_c.
        det_ab.add_cluster("c_c", c_c_varied)
        assert det_ab.atlas_size == len(c_a) + len(c_b) + len(c_c_varied)

        # Existing cluster thresholds have exact 0.0 drift.
        for cname, tau in before_thresh.items():
            assert det_ab.per_cluster_thresholds[cname] == tau
        if before_geo_thresh is not None and det_ab.geo_per_cluster_thresholds is not None:
            for cname, tau in before_geo_thresh.items():
                assert det_ab.geo_per_cluster_thresholds[cname] == tau

        # Existing probes have exact 0.0 drift on ALL Axis 1 fields (ignoring the new cluster entry in per_cluster_*).
        for p, r_before in zip(probes_existing, before_res):
            r_after = det_ab.score_axis1(p)
            assert r_after.closest_cluster == r_before.closest_cluster
            assert r_after.atlas_nearest_k_rms_dist == r_before.atlas_nearest_k_rms_dist
            assert r_after.atlas_global_rms_norm == r_before.atlas_global_rms_norm
            assert r_after.atlas_threshold == r_before.atlas_threshold
            assert r_after.atlas_ood_ratio == r_before.atlas_ood_ratio
            assert r_after.is_ood_atlas == r_before.is_ood_atlas
            assert r_after.local_block_ood_ratio == r_before.local_block_ood_ratio
            assert r_after.geodesic_block_ood_ratio == r_before.geodesic_block_ood_ratio
            assert r_after.dominant_atlas_block == r_before.dominant_atlas_block
            assert r_after.top_atlas_drivers == r_before.top_atlas_drivers
            for cname in ("c_a", "c_b"):
                assert r_after.per_cluster_min_dist[cname] == r_before.per_cluster_min_dist[cname]
                assert (
                    r_after.per_cluster_nearest_k_dist[cname]
                    == r_before.per_cluster_nearest_k_dist[cname]
                )
                assert r_after.per_cluster_ood_ratio[cname] == r_before.per_cluster_ood_ratio[cname]

        # fit(A+B+C) matches fit(A+B).add_cluster("c_c", ...) with max_abs_diff == 0.0.
        det_abc = TwoAxisOODDetector(cfg).fit(
            c_a + c_b + c_c_varied,
            cluster_labels=["c_a"] * len(c_a) + ["c_b"] * len(c_b) + ["c_c"] * len(c_c_varied),
        )
        for p in (*probes_existing, probe_new, probe_ood):
            assert det_ab.score_axis1(p).to_dict() == det_abc.score_axis1(p).to_dict()

        # JSON roundtrip preserves exact scoring AND subsequent add_cluster() capability.
        det_ab_fresh = TwoAxisOODDetector(cfg).fit(
            c_a + c_b, cluster_labels=["c_a"] * len(c_a) + ["c_b"] * len(c_b)
        )
        restored_ab = TwoAxisOODDetector.from_json(det_ab_fresh.to_json())
        for p in (*probes_existing, probe_new, probe_ood):
            assert restored_ab.score_axis1(p).to_dict() == det_ab_fresh.score_axis1(p).to_dict()
        restored_ab.add_cluster("c_c", c_c_varied)
        for p in (*probes_existing, probe_new, probe_ood):
            assert restored_ab.score_axis1(p).to_dict() == det_abc.score_axis1(p).to_dict()


def test_u25a_add_cluster_validation_singleton_and_legacy_global_compat() -> None:
    c_a = [_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2) for i in range(4)]
    c_b = [_make_clique_blocks_graph(n_blocks=6, block_size=6, seed=10 + i) for i in range(4)]

    # Unfitted add_cluster -> RuntimeError
    with pytest.raises(RuntimeError):
        TwoAxisOODDetector().add_cluster("c_b", c_b)

    # scaling_mode="global" -> ValueError
    det_glob = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6, scaling_mode="global")
    ).fit(c_a, cluster_labels=["c_a"] * len(c_a))
    with pytest.raises(ValueError, match="scaling_mode"):
        det_glob.add_cluster("c_b", c_b)

    # threshold_mode != "cluster_robust" -> ValueError
    det_gr = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6, threshold_mode="global_robust")
    ).fit(c_a, cluster_labels=["c_a"] * len(c_a))
    with pytest.raises(ValueError, match="threshold_mode"):
        det_gr.add_cluster("c_b", c_b)

    # cluster_labels is None -> RuntimeError
    det_nolbl = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6)).fit(c_a)
    with pytest.raises(RuntimeError, match="cluster_labels"):
        det_nolbl.add_cluster("c_b", c_b)

    # Invalid label / duplicate label / <2 graphs / non-GhostGraph -> ValueError
    det_ci = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6)).fit(
        c_a, cluster_labels=["c_a"] * len(c_a)
    )
    with pytest.raises(ValueError, match="cluster_label"):
        det_ci.add_cluster("   ", c_b)
    with pytest.raises(ValueError, match="already exists"):
        det_ci.add_cluster("c_a", c_b)
    with pytest.raises(ValueError, match="at least 2"):
        det_ci.add_cluster("c_b", [c_b[0]])
    with pytest.raises(ValueError, match="GhostGraph"):
        det_ci.add_cluster("c_b", [c_b[0], "not_a_graph"])  # type: ignore[list-item]

    # Singleton cluster (m_c == 1) in fit() must not crash and must return finite scores.
    det_single = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6)).fit(
        c_a + [c_b[0]], cluster_labels=["c_a"] * len(c_a) + ["singleton_b"]
    )
    res_single = det_single.score_axis1(c_b[1])
    assert np.isfinite(res_single.atlas_ood_ratio)
    assert np.isfinite(res_single.per_cluster_ood_ratio["singleton_b"])

    # Legacy JSON lacking scaling_mode falls back strictly to "global" with 0.0 diff.
    det_legacy_src = TwoAxisOODDetector(
        TwoAxisOODConfig(k_neighbors=2, n_null_rewires=6, scaling_mode="global", seed=7)
    ).fit(c_a + c_b, cluster_labels=["c_a"] * len(c_a) + ["c_b"] * len(c_b))
    probe = _make_long_ladder_graph(length=18, seed=77)
    r_expected = det_legacy_src.score_axis1(probe)

    legacy_dict = det_legacy_src.to_dict()
    for k in ("scaling_mode", "cluster_scale_rel_floor", "cluster_scale_abs_floor"):
        legacy_dict["config"].pop(k, None)
    legacy_dict.pop("cluster_scalers", None)
    legacy_dict.pop("geo_cluster_scalers", None)
    restored_legacy = TwoAxisOODDetector.from_json(json.dumps(legacy_dict, allow_nan=False))
    assert restored_legacy.config.scaling_mode == "global"
    assert restored_legacy.score_axis1(probe).to_dict() == r_expected.to_dict()

    # Corrupted cluster_scalers row count or diverged per_cluster_thresholds -> ValueError
    ci_dict = det_ci.to_dict()
    bad_rows = json.loads(json.dumps(ci_dict))
    bad_rows["cluster_scalers"]["c_a"]["z_atlas"] = bad_rows["cluster_scalers"]["c_a"]["z_atlas"][:-1]
    with pytest.raises(ValueError, match="row count"):
        TwoAxisOODDetector.from_dict(bad_rows)

    bad_thr = json.loads(json.dumps(ci_dict))
    bad_thr["per_cluster_thresholds"]["c_a"] = 999.0
    with pytest.raises(ValueError, match="does not match"):
        TwoAxisOODDetector.from_dict(bad_thr)


# ---------------------------------------------------------------------------
# 15. U2.5-A: AST No Domain Hardcoding, OFAT 3 New Params & Extreme Scale (U25A-G4)
# ---------------------------------------------------------------------------


def test_u25a_ast_no_hardcoded_domains() -> None:
    path = _REPO_ROOT / "src" / "ghost" / "genesis" / "ood_detector.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    forbidden_domains = ("pendulum", "lorenz", "modular", "maze")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_low = node.value.lower()
            for dom in forbidden_domains:
                assert dom not in val_low, f"Hardcoded domain {dom!r} in string literal {node.value!r}"
        elif isinstance(node, ast.Name):
            name_low = node.id.lower()
            for dom in forbidden_domains:
                assert dom not in name_low, f"Hardcoded domain {dom!r} in identifier {node.id!r}"


def test_u25a_ofat_new_scaling_parameters_and_extreme_scale() -> None:
    # Tight cluster + wider cluster so scaling_mode, rel_floor, and abs_floor all have measurable effect.
    c_tight = [_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=1) for i in range(5)]
    c_wide = [_make_clique_blocks_graph(n_blocks=6, block_size=6, seed=10 + i) for i in range(5)]
    atlas = c_tight + c_wide
    labels = ["c_tight"] * len(c_tight) + ["c_wide"] * len(c_wide)
    probe = _make_ring_knn_graph(n=36, k_half=4, seed=99, noise_swaps=1)

    base_kwargs: dict[str, object] = dict(
        k_neighbors=2,
        n_null_rewires=6,
        threshold_mode="cluster_robust",
        scaling_mode="cluster_independent",
        cluster_scale_rel_floor=0.15,
        cluster_scale_abs_floor=0.05,
        seed=5,
    )
    det_base = TwoAxisOODDetector(TwoAxisOODConfig(**base_kwargs)).fit(atlas, cluster_labels=labels)
    r_base = det_base.score_axis1(probe)

    # OFAT 1: scaling_mode ("cluster_independent" vs "global")
    det_glob = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_kwargs, "scaling_mode": "global"})
    ).fit(atlas, cluster_labels=labels)
    r_glob = det_glob.score_axis1(probe)
    assert r_glob.atlas_ood_ratio != r_base.atlas_ood_ratio
    assert dict(det_glob.per_cluster_thresholds) != dict(det_base.per_cluster_thresholds)

    # OFAT 2: cluster_scale_rel_floor (0.0 vs 0.60)
    det_rel_low = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_kwargs, "cluster_scale_rel_floor": 0.0})
    ).fit(atlas, cluster_labels=labels)
    det_rel_high = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_kwargs, "cluster_scale_rel_floor": 0.60})
    ).fit(atlas, cluster_labels=labels)
    assert det_rel_low.score_axis1(probe).atlas_ood_ratio != det_rel_high.score_axis1(probe).atlas_ood_ratio

    # OFAT 3: cluster_scale_abs_floor (1e-3 vs 1.0)
    det_abs_low = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_kwargs, "cluster_scale_abs_floor": 1e-3})
    ).fit(atlas, cluster_labels=labels)
    det_abs_high = TwoAxisOODDetector(
        TwoAxisOODConfig(**{**base_kwargs, "cluster_scale_abs_floor": 1.0})
    ).fit(atlas, cluster_labels=labels)
    assert det_abs_low.score_axis1(probe).atlas_ood_ratio != det_abs_high.score_axis1(probe).atlas_ood_ratio

    # Strict validation for new config parameters.
    with pytest.raises(ValueError, match="scaling_mode"):
        TwoAxisOODConfig(scaling_mode="invalid")
    with pytest.raises(ValueError, match="cluster_scale_rel_floor"):
        TwoAxisOODConfig(cluster_scale_rel_floor=-0.01)
    with pytest.raises(ValueError, match="cluster_scale_rel_floor"):
        TwoAxisOODConfig(cluster_scale_rel_floor=float("nan"))
    with pytest.raises(ValueError, match="cluster_scale_abs_floor"):
        TwoAxisOODConfig(cluster_scale_abs_floor=0.0)
    with pytest.raises(ValueError, match="cluster_scale_abs_floor"):
        TwoAxisOODConfig(cluster_scale_abs_floor=float("inf"))

    # Extreme-scale (+/-1e2..1e4) & constant-feature finite stability under cluster_independent.
    const_cluster = [
        _make_ring_knn_graph(n=30, k_half=2, seed=0, noise_swaps=0, weight_scale=1e-4)
        for _ in range(4)
    ]
    huge_cluster = [
        _make_ring_knn_graph(n=30, k_half=3, seed=i, noise_swaps=1, weight_scale=1e4)
        for i in range(4)
    ]
    for include_ew in (False, True):
        det_ext = TwoAxisOODDetector(
            TwoAxisOODConfig(
                k_neighbors=2,
                n_null_rewires=6,
                scaling_mode="cluster_independent",
                include_edge_weights=include_ew,
                seed=0,
            )
        ).fit(
            const_cluster + huge_cluster,
            cluster_labels=["const"] * len(const_cluster) + ["huge"] * len(huge_cluster),
        )
        for scale in (1e-4, 1e2, 1e4):
            g_probe = _make_ring_knn_graph(n=30, k_half=2, seed=42, noise_swaps=1, weight_scale=scale)
            r1 = det_ext.score_axis1(g_probe)
            r_full = det_ext.score(g_probe, seed=3)
            assert len(json.dumps(r1.to_dict(include_timing=True), allow_nan=False)) > 0
            assert len(json.dumps(r_full.to_dict(include_timing=True), allow_nan=False)) > 0


# ---------------------------------------------------------------------------
# 16. U2.5-C: Axis 2 Quantization Edge Case, Cauchy M-Estimator, OFAT, Compat & AST
# ---------------------------------------------------------------------------


def test_u25c_cauchy_rms_and_effective_z() -> None:
    """_axis2_robust_rms and _cauchy_effective_z match L2 for None/small |z| and damp spikes monotonically."""
    # 1. Exact L2 identity when cauchy_scale is None.
    vec = np.array([-3.0, -0.5, 0.0, 1.25, 250.0, -170.0], dtype=np.float64)
    full_rms = float(np.sqrt(np.mean(vec * vec)))
    assert _axis2_robust_rms(vec, None) == pytest.approx(full_rms, rel=0.0, abs=1e-12)
    assert np.allclose(_cauchy_effective_z(vec, None), np.abs(vec), rtol=0.0, atol=1e-12)

    # 2. Second-order asymptotic match for small deviations (|z| = 1e-4, s = 1.5).
    small = np.array([-1e-4, 1e-4, 0.5e-4], dtype=np.float64)
    eff_small = _cauchy_effective_z(small, 1.5)
    assert np.allclose(eff_small, np.abs(small), rtol=1e-7, atol=1e-12)
    small_rms = float(np.sqrt(np.mean(small * small)))
    assert _axis2_robust_rms(small, 1.5) == pytest.approx(small_rms, rel=1e-7, abs=1e-12)

    # 3. Heavy compression of single & multi-spike vectors while remaining strictly monotonic in |z|.
    spike_vec = np.array([1.0] * 18 + [250.0, 170.0], dtype=np.float64)
    l2_spike_rms = _axis2_robust_rms(spike_vec, None)
    cauchy_spike_rms = _axis2_robust_rms(spike_vec, 1.5)
    assert l2_spike_rms > 60.0
    assert cauchy_spike_rms < 3.0
    # Self-consistency: RMS of effective_z equals _axis2_robust_rms.
    eff_spike = _cauchy_effective_z(spike_vec, 1.5)
    assert float(np.sqrt(np.mean(eff_spike * eff_spike))) == pytest.approx(
        cauchy_spike_rms, rel=0.0, abs=1e-12
    )

    grid = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 3.0, 10.0, 170.0, 250.0], dtype=np.float64)
    eff_grid = _cauchy_effective_z(grid, 1.5)
    assert bool(np.all(np.diff(eff_grid) > 0.0))
    rms_vals = [_axis2_robust_rms(np.array([1.0, g], dtype=np.float64), 1.5) for g in grid]
    assert bool(np.all(np.diff(rms_vals) > 0.0))


def test_u25c_axis2_integer_diameter_quantization_edge_case() -> None:
    """Real dense rewired GhostGraph exhibits legacy single-dim quantization spike dampened by Cauchy M-estimator."""
    n = 72
    adj_mat = np.zeros((n, n), dtype=bool)
    for i in range(70):
        for off in range(1, 6):
            j = (i + off) % 70
            adj_mat[i, j] = True
            adj_mat[j, i] = True
    for u, targets in ((70, (0, 1)), (71, (35, 36))):
        for v in targets:
            adj_mat[u, v] = True
            adj_mat[v, u] = True
    iu, iv = np.nonzero(adj_mat)
    base_dense = GhostGraph(
        world_id="synth_dense_quant",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=np.column_stack((iu, iv)).astype(np.int64),
        edge_weights=np.ones(iu.shape[0], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )
    rw_quant = make_rewired_null_ghost(
        base_dense, seed=119, mode="degree_preserving", n_swaps_factor=10
    )

    det_legacy = TwoAxisOODDetector(
        TwoAxisOODConfig(
            n_null_rewires=25,
            axis2_cauchy_scale=None,
            seed=0,
        )
    )
    det_new = TwoAxisOODDetector(TwoAxisOODConfig(n_null_rewires=25, seed=0))

    res_legacy = det_legacy.score_axis2(rw_quant, seed=519)
    res_new = det_new.score_axis2(rw_quant, seed=519)

    # Legacy L2 config explodes on integer-diameter quantization; Cauchy default rejects it cleanly
    # and reports damped effective contributions in top_struct_drivers.
    assert res_legacy.is_structured is True
    assert res_legacy.struct_z_score > 20.0
    assert res_legacy.top_struct_drivers[0][1] > 50.0
    assert res_new.is_structured is False
    assert res_new.struct_z_score < 3.0
    assert res_new.top_struct_drivers[0][1] < 10.0

    # Genuine structured graphs remain strongly structured under new defaults.
    for g_struct in (
        _make_ring_knn_graph(n=48, k_half=3, seed=7, noise_swaps=2),
        _make_clique_blocks_graph(n_blocks=6, block_size=8, seed=9),
    ):
        r_struct = det_new.score_axis2(g_struct, seed=41)
        assert r_struct.is_structured is True
        assert r_struct.struct_z_score > 10.0


def test_u25c_axis2_ofat_wiring_and_strict_validation() -> None:
    """axis2_cauchy_scale measurably alters score_axis2() (OFAT) and validates strictly."""
    probe = _make_clique_blocks_graph(n_blocks=6, block_size=6, seed=23)

    res_none = TwoAxisOODDetector(
        TwoAxisOODConfig(n_null_rewires=10, axis2_cauchy_scale=None, seed=11)
    ).score_axis2(probe, seed=11)
    res_1p5 = TwoAxisOODDetector(
        TwoAxisOODConfig(n_null_rewires=10, axis2_cauchy_scale=1.5, seed=11)
    ).score_axis2(probe, seed=11)
    res_4p0 = TwoAxisOODDetector(
        TwoAxisOODConfig(n_null_rewires=10, axis2_cauchy_scale=4.0, seed=11)
    ).score_axis2(probe, seed=11)

    assert len({res_none.struct_null_rms_dist, res_1p5.struct_null_rms_dist, res_4p0.struct_null_rms_dist}) == 3
    assert len({res_none.struct_z_score, res_1p5.struct_z_score, res_4p0.struct_z_score}) == 3

    for bad_val in (True, False, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), "1.5"):
        with pytest.raises(ValueError, match="axis2_cauchy_scale"):
            TwoAxisOODConfig(axis2_cauchy_scale=bad_val)  # type: ignore[arg-type]


def test_u25c_axis2_serialization_roundtrip_and_legacy_json_fallback() -> None:
    """Default axis2_cauchy_scale=1.5 roundtrips bit-identically; legacy JSON falls back to None."""
    atlas = [_make_ring_knn_graph(n=36, k_half=3, seed=i, noise_swaps=2) for i in range(5)]
    labels = ["ring"] * len(atlas)
    probe = _make_clique_blocks_graph(n_blocks=6, block_size=6, seed=31)

    det_new = TwoAxisOODDetector(TwoAxisOODConfig(k_neighbors=2, n_null_rewires=8, seed=7)).fit(
        atlas, cluster_labels=labels
    )
    assert det_new.config.axis2_cauchy_scale == 1.5

    restored_new = TwoAxisOODDetector.from_json(det_new.to_json())
    assert restored_new.config.axis2_cauchy_scale == 1.5
    assert det_new.score(probe, seed=19).to_dict() == restored_new.score(probe, seed=19).to_dict()

    # Legacy JSON with axis2_cauchy_scale stripped must match explicit axis2_cauchy_scale=None bit-for-bit.
    det_explicit_legacy = TwoAxisOODDetector(
        TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=8,
            axis2_cauchy_scale=None,
            seed=7,
        )
    ).fit(atlas, cluster_labels=labels)
    payload = det_new.to_dict()
    payload["config"].pop("axis2_cauchy_scale", None)

    restored_legacy = TwoAxisOODDetector.from_json(json.dumps(payload, allow_nan=False))
    assert restored_legacy.config.axis2_cauchy_scale is None
    assert (
        restored_legacy.score(probe, seed=19).to_dict()
        == det_explicit_legacy.score(probe, seed=19).to_dict()
    )


def test_u25c_axis2_extreme_scale_degenerate_and_ast_no_feature_hardcoding() -> None:
    """Extreme edge-weight scales and degenerate n_active <= 2 graphs stay finite; AST bans feature/domain hardcoding."""
    det_no_ew = TwoAxisOODDetector(TwoAxisOODConfig(n_null_rewires=8, include_edge_weights=False, seed=0))
    det_with_ew = TwoAxisOODDetector(TwoAxisOODConfig(n_null_rewires=8, include_edge_weights=True, seed=0))

    g_tiny = _make_ring_knn_graph(n=24, k_half=2, seed=1, weight_scale=1e-4)
    g_huge = _make_ring_knn_graph(n=24, k_half=2, seed=2, weight_scale=1e4)
    g_one_edge = GhostGraph(
        world_id="degen_one_edge",
        anchor_ids=np.arange(10, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=np.array([[0, 1], [1, 0]], dtype=np.int64),
        edge_weights=np.array([1.0, 1.0], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )
    g_two_edges = GhostGraph(
        world_id="degen_two_edges",
        anchor_ids=np.arange(10, dtype=np.int64),
        source_ids=("a", "b"),
        adjacency_indices=np.array([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64),
        edge_weights=np.array([1e-4, 1e-4, 1e4, 1e4], dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )

    for det in (det_no_ew, det_with_ew):
        for g in (g_tiny, g_huge, g_one_edge, g_two_edges):
            res = det.score_axis2(g, seed=5)
            serialized = json.dumps(res.to_dict(include_timing=True), allow_nan=False)
            assert len(serialized) > 0
            assert np.isfinite(res.struct_z_score)
            assert np.isfinite(res.struct_null_rms_dist)
        assert det.score_axis2(g_one_edge, seed=5).n_active_topo_dims <= 2

    # AST audit: zero hardcoded domain names and zero hardcoded specific topology feature names.
    path = _REPO_ROOT / "src" / "ghost" / "genesis" / "ood_detector.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    forbidden_tokens = (
        "pendulum",
        "lorenz",
        "modular",
        "maze",
        "dyck",
        "dfa",
        "geo_diam",
        "geo_gromov",
        "geo_mean_norm",
        "geo_ball_",
        "geo_ecc_",
        "transitivity",
        "heat_kernel",
        "rw_p",
        "lap_eig",
        "lcc_fiedler",
        "degree_assortativity",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_low = node.value.lower()
            for tok in forbidden_tokens:
                assert tok not in val_low, (
                    f"Hardcoded token {tok!r} in string literal {node.value!r}"
                )
        elif isinstance(node, ast.Name):
            name_low = node.id.lower()
            for tok in forbidden_tokens:
                assert tok not in name_low, f"Hardcoded token {tok!r} in identifier {node.id!r}"
