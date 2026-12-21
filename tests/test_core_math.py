"""Mathematical invariant and falsification tests for Project Ghost (M1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ghost.core import (
    CalibrationResult,
    ConsensusResult,
    EmbeddingBundle,
    GhostGraph,
    LayerMaxCalibrationResult,
    LocalChart,
    build_local_chart,
    calibrate_layer_matrix_max,
    calibrate_pair,
    chart_to_adjacency_mask,
    chart_to_neighbor_sets,
    compute_local_overlap,
    extract_consensus_ghost,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ring_points(n: int = 60) -> np.ndarray:
    """Return N evenly spaced points on the unit circle S^1 in R^2."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def _random_orthonormal_embedding(
    rng: np.random.Generator, low_dim_pts: np.ndarray, target_dim: int
) -> np.ndarray:
    """Embed (N, d) points into R^{target_dim} via a random orthonormal basis."""
    d = low_dim_pts.shape[1]
    assert target_dim >= d
    gaussian = rng.standard_normal((target_dim, d))
    q, _ = np.linalg.qr(gaussian, mode="reduced")  # (target_dim, d), Q^T Q = I_d
    return low_dim_pts @ q.T


def _make_random_bundle(
    rng: np.random.Generator,
    n: int,
    dim: int,
    body_id: str,
    layer_name: str = "layer_0",
) -> EmbeddingBundle:
    anchor_ids = np.arange(n, dtype=np.int64)
    emb = rng.standard_normal((n, dim))
    return EmbeddingBundle(
        body_id=body_id,
        layer_name=layer_name,
        anchor_ids=anchor_ids,
        embeddings=emb,
    )


def _directed_edges_from_chart(chart: LocalChart, mutual: bool = True) -> set[tuple[int, int]]:
    mask = chart_to_adjacency_mask(chart, min_weight=0.0)
    if mutual:
        mask = mask & mask.T
    rows, cols = np.nonzero(mask)
    return {(int(u), int(v)) for u, v in zip(rows, cols)}


def _directed_edges_from_ghost(ghost: GhostGraph) -> set[tuple[int, int]]:
    return {(int(u), int(v)) for u, v in ghost.adjacency_indices}


# ---------------------------------------------------------------------------
# 1. Width (dimensionality) bias resistance (R1-2, R1-5 #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [8, 64, 512])
def test_width_bias_resistance(dim: int) -> None:
    """Calibrated alignment of independent random embeddings stays near 0 across 64x dim growth."""
    n = 80
    k = 8
    seeds = (0, 1, 2, 3, 4)
    calibrated_scores: list[float] = []
    raw_scores: list[float] = []

    for s in seeds:
        rng = np.random.default_rng(1000 * dim + s)
        bundle_a = _make_random_bundle(rng, n=n, dim=dim, body_id="rand_a")
        bundle_b = _make_random_bundle(rng, n=n, dim=dim, body_id="rand_b")

        chart_a = build_local_chart(bundle_a, k=k, metric="cosine")
        chart_b = build_local_chart(bundle_b, k=k, metric="cosine")

        res = calibrate_pair(chart_a, chart_b, n_permutations=200, seed=s, mode="jaccard")
        assert isinstance(res, CalibrationResult)
        assert math.isfinite(res.raw_score)
        assert math.isfinite(res.calibrated_score)
        assert math.isfinite(res.z_score)
        assert 0.0 < res.p_value <= 1.0

        raw_scores.append(res.raw_score)
        calibrated_scores.append(res.calibrated_score)

    mean_calibrated = float(np.mean(calibrated_scores))
    assert abs(mean_calibrated) < 0.08, (
        f"dim={dim}: expected |mean(calibrated_score)| < 0.08, got {mean_calibrated:.4f} "
        f"(mean_raw={float(np.mean(raw_scores)):.4f})"
    )


# ---------------------------------------------------------------------------
# 2. Depth (multi-layer max) bias resistance (R1-2, R1-5 #2)
# ---------------------------------------------------------------------------


def test_depth_bias_resistance() -> None:
    """Multi-layer max calibration removes multiple-comparison inflation on 6x6 independent charts."""
    n = 80
    k = 8
    dim = 64
    n_layers = 6
    seeds = (0, 1, 2, 3, 4)

    calibrated_scores: list[float] = []
    p_values: list[float] = []
    raw_maxes: list[float] = []
    raw_means: list[float] = []

    for s in seeds:
        rng = np.random.default_rng(5000 + s)
        charts_a = [
            build_local_chart(
                _make_random_bundle(rng, n=n, dim=dim, body_id="body_a", layer_name=f"l{la}"),
                k=k,
                metric="cosine",
            )
            for la in range(n_layers)
        ]
        charts_b = [
            build_local_chart(
                _make_random_bundle(rng, n=n, dim=dim, body_id="body_b", layer_name=f"l{lb}"),
                k=k,
                metric="cosine",
            )
            for lb in range(n_layers)
        ]

        res = calibrate_layer_matrix_max(
            charts_a, charts_b, n_permutations=100, seed=s, mode="jaccard"
        )
        assert isinstance(res, LayerMaxCalibrationResult)
        assert res.raw_matrix.shape == (n_layers, n_layers)
        assert res.raw_max == pytest.approx(float(np.max(res.raw_matrix)))
        assert res.raw_max > float(np.mean(res.raw_matrix))
        assert abs(res.calibrated_score) < 0.15

        raw_maxes.append(res.raw_max)
        raw_means.append(float(np.mean(res.raw_matrix)))
        calibrated_scores.append(res.calibrated_score)
        p_values.append(res.p_value)

    mean_calibrated = float(np.mean(calibrated_scores))
    mean_p_value = float(np.mean(p_values))
    assert abs(mean_calibrated) < 0.15, (
        f"Expected |mean(calibrated_score)| < 0.15, got {mean_calibrated:.4f}"
    )
    assert mean_p_value > 0.05, (
        f"Expected non-significant mean p_value > 0.05 under null, got {mean_p_value:.4f}"
    )


# ---------------------------------------------------------------------------
# 3. Cross-dimension, rotation, and scaling invariance (R1-1, R1-2, R1-5 #3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_cross_dimension_rotation_scaling_invariance(metric: str) -> None:
    """2D ring projected orthogonally + scaled into D1=16 and D2=128 retains >0.90 alignment."""
    n = 60
    k = 6
    ring_2d = _make_ring_points(n)
    anchor_ids = np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(2026)
    emb_16 = 0.35 * _random_orthonormal_embedding(rng, ring_2d, target_dim=16)
    emb_128 = 17.5 * _random_orthonormal_embedding(rng, ring_2d, target_dim=128)

    bundle_a = EmbeddingBundle(
        body_id="body_d16",
        layer_name="latent",
        anchor_ids=anchor_ids,
        embeddings=emb_16,
    )
    bundle_b = EmbeddingBundle(
        body_id="body_d128",
        layer_name="latent",
        anchor_ids=anchor_ids,
        embeddings=emb_128,
    )

    chart_a = build_local_chart(bundle_a, k=k, metric=metric)
    chart_b = build_local_chart(bundle_b, k=k, metric=metric)

    res = calibrate_pair(chart_a, chart_b, n_permutations=200, seed=42, mode="jaccard")
    assert res.calibrated_score > 0.90, (
        f"metric={metric}: expected calibrated_score > 0.90, got {res.calibrated_score:.4f}"
    )
    assert res.p_value < 0.02, (
        f"metric={metric}: expected p_value < 0.02, got {res.p_value:.4f}"
    )


# ---------------------------------------------------------------------------
# 4. Consensus purity improvement / denoising (R1-3, R1-5 #4)
# ---------------------------------------------------------------------------


def test_consensus_purity_improvement() -> None:
    """Consensus Ghost from 3 noisy ring bodies has higher Precision than single-body average."""
    n = 60
    k = 6
    ring_2d = _make_ring_points(n)
    anchor_ids = np.arange(n, dtype=np.int64)

    # Ground-truth ring neighborhood (noise-free)
    gt_bundle = EmbeddingBundle(
        body_id="ground_truth",
        layer_name="s1",
        anchor_ids=anchor_ids,
        embeddings=ring_2d,
    )
    gt_chart = build_local_chart(gt_bundle, k=k, metric="euclidean")
    true_edges = _directed_edges_from_chart(gt_chart, mutual=True)
    assert len(true_edges) > 0

    rng = np.random.default_rng(77)
    noise_std = 0.14
    noisy_charts: list[LocalChart] = []
    individual_precisions: list[float] = []

    for body_idx, target_dim in enumerate((8, 32, 64)):
        noisy_2d = ring_2d + rng.normal(0.0, noise_std, size=ring_2d.shape)
        emb = _random_orthonormal_embedding(rng, noisy_2d, target_dim=target_dim)
        bundle = EmbeddingBundle(
            body_id=f"noisy_body_{body_idx}",
            layer_name="hidden",
            anchor_ids=anchor_ids,
            embeddings=emb,
        )
        chart = build_local_chart(bundle, k=k, metric="euclidean")
        noisy_charts.append(chart)

        pred_edges = _directed_edges_from_chart(chart, mutual=True)
        precision = len(pred_edges & true_edges) / max(len(pred_edges), 1)
        individual_precisions.append(precision)

    consensus = extract_consensus_ghost(
        world_id="ring_s1",
        charts=noisy_charts,
        min_agreement=0.67,
        mutual=True,
        n_permutations=200,
        seed=7,
    )
    assert isinstance(consensus, ConsensusResult)
    assert consensus.ghost is not None
    assert consensus.ghost.n_edges >= 1
    assert consensus.mean_calibrated_alignment > 0.30

    consensus_edges = _directed_edges_from_ghost(consensus.ghost)
    consensus_precision = len(consensus_edges & true_edges) / len(consensus_edges)
    mean_single_precision = float(np.mean(individual_precisions))

    assert consensus_precision > mean_single_precision, (
        f"Expected consensus precision ({consensus_precision:.4f}) > "
        f"mean single-body precision ({mean_single_precision:.4f})"
    )


# ---------------------------------------------------------------------------
# 5. Independent random bodies return ghost=None cleanly (R1-3, R1-5 #5)
# ---------------------------------------------------------------------------


def test_independent_random_returns_none_ghost() -> None:
    """3 independent random bodies with min_agreement=0.8 yield ghost=None without crashing."""
    n = 80
    k = 6
    dim = 32
    rng = np.random.default_rng(999)

    charts = [
        build_local_chart(
            _make_random_bundle(rng, n=n, dim=dim, body_id=f"untrained_{idx}"),
            k=k,
            metric="cosine",
        )
        for idx in range(3)
    ]

    consensus = extract_consensus_ghost(
        world_id="null_world",
        charts=charts,
        min_agreement=0.8,
        mutual=True,
        n_permutations=200,
        seed=13,
    )
    assert consensus.ghost is None
    assert consensus.edge_agreement_ratios.shape == (0,)
    assert len(consensus.pairwise_calibrations) == 3
    assert abs(consensus.mean_calibrated_alignment) < 0.15


# ---------------------------------------------------------------------------
# 6. Determinism & bit-for-bit reproducibility (R1-1, R1-2, R1-3, R1-5 #6)
# ---------------------------------------------------------------------------


def test_determinism_and_reproducibility() -> None:
    """Identical inputs and seeds produce bit-for-bit identical outputs across all M1 APIs."""
    # Exact tie-breaking check: equidistant points on simplex / identical coordinates
    anchor_ids = np.arange(6, dtype=np.int64)
    tied_emb = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    tied_bundle = EmbeddingBundle(
        body_id="tied",
        layer_name="l0",
        anchor_ids=anchor_ids,
        embeddings=tied_emb,
    )
    tied_chart_1 = build_local_chart(tied_bundle, k=2, metric="euclidean")
    tied_chart_2 = build_local_chart(tied_bundle, k=2, metric="euclidean")
    assert np.array_equal(tied_chart_1.neighbors, tied_chart_2.neighbors)
    assert np.array_equal(tied_chart_1.weights, tied_chart_2.weights)
    # For anchor 0, anchors 1, 2, 3 all have distance 0 -> ascending index picks [1, 2]
    assert np.array_equal(tied_chart_1.neighbors[0], np.array([1, 2], dtype=np.int64))

    rng = np.random.default_rng(123)
    b1 = _make_random_bundle(rng, n=30, dim=12, body_id="b1")
    b2 = _make_random_bundle(rng, n=30, dim=12, body_id="b2")
    b3 = _make_random_bundle(rng, n=30, dim=12, body_id="b3")

    c1 = build_local_chart(b1, k=5, metric="cosine")
    c2 = build_local_chart(b2, k=5, metric="cosine")
    c3 = build_local_chart(b3, k=5, metric="cosine")

    cal_a = calibrate_pair(c1, c2, n_permutations=80, seed=314)
    cal_b = calibrate_pair(c1, c2, n_permutations=80, seed=314)
    assert cal_a == cal_b

    lmax_a = calibrate_layer_matrix_max([c1, c2], [c2, c3], n_permutations=50, seed=271)
    lmax_b = calibrate_layer_matrix_max([c1, c2], [c2, c3], n_permutations=50, seed=271)
    assert lmax_a.best_pair == lmax_b.best_pair
    assert lmax_a.raw_max == lmax_b.raw_max
    assert lmax_a.calibrated_score == lmax_b.calibrated_score
    assert lmax_a.z_score == lmax_b.z_score
    assert lmax_a.p_value == lmax_b.p_value
    assert np.array_equal(lmax_a.raw_matrix, lmax_b.raw_matrix)

    cons_a = extract_consensus_ghost(
        world_id="det_world",
        charts=[c1, c2, c3],
        min_agreement=0.34,
        mutual=False,
        n_permutations=60,
        seed=99,
    )
    cons_b = extract_consensus_ghost(
        world_id="det_world",
        charts=[c1, c2, c3],
        min_agreement=0.34,
        mutual=False,
        n_permutations=60,
        seed=99,
    )
    assert cons_a.mean_calibrated_alignment == cons_b.mean_calibrated_alignment
    assert cons_a.pairwise_calibrations == cons_b.pairwise_calibrations
    assert np.array_equal(cons_a.edge_agreement_ratios, cons_b.edge_agreement_ratios)
    assert (cons_a.ghost is None) == (cons_b.ghost is None)
    if cons_a.ghost is not None and cons_b.ghost is not None:
        assert np.array_equal(cons_a.ghost.adjacency_indices, cons_b.ghost.adjacency_indices)
        assert np.array_equal(cons_a.ghost.edge_weights, cons_b.ghost.edge_weights)


# ---------------------------------------------------------------------------
# 7. Edge cases, guards, and contract enforcement (R1-1, R1-2, R1-3)
# ---------------------------------------------------------------------------


def test_knn_guards_and_mutual_only_contract() -> None:
    anchor_ids = np.arange(5, dtype=np.int64)

    # Zero-norm vector must be explicitly rejected for cosine metric (no NaN leak)
    zero_emb = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [-1.0, 0.5],
        ],
        dtype=np.float64,
    )
    zero_bundle = EmbeddingBundle(
        body_id="z",
        layer_name="l0",
        anchor_ids=anchor_ids,
        embeddings=zero_emb,
    )
    with pytest.raises(ValueError, match="norm"):
        build_local_chart(zero_bundle, k=2, metric="cosine")

    # Euclidean metric must handle zero-norm vectors cleanly
    euc_chart = build_local_chart(zero_bundle, k=2, metric="euclidean")
    assert euc_chart.neighbors.shape == (5, 2)
    assert bool(np.all(np.isfinite(euc_chart.weights)))
    assert bool(np.all(euc_chart.weights > 0.0))

    # Unsupported metric raises ValueError
    with pytest.raises(ValueError, match="Unsupported metric"):
        build_local_chart(zero_bundle, k=2, metric="manhattan")

    # mutual_only=True preserves (N, k) shape and sets non-mutual weights to 0.0
    # Point 4 is far away, so 4 points to {0, 1} while {0, 1} do not point back to 4.
    asym_emb = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [0.3, 0.0],
            [100.0, 0.0],
        ],
        dtype=np.float64,
    )
    asym_bundle = EmbeddingBundle(
        body_id="asym",
        layer_name="l0",
        anchor_ids=anchor_ids,
        embeddings=asym_emb,
    )
    mutual_chart = build_local_chart(asym_bundle, k=2, metric="euclidean", mutual_only=True)
    assert mutual_chart.neighbors.shape == (5, 2)
    assert mutual_chart.weights.shape == (5, 2)
    # Anchor 4 has no mutual neighbors -> all its weights are 0.0
    assert np.all(mutual_chart.weights[4] == 0.0)
    neighbor_sets = chart_to_neighbor_sets(mutual_chart, min_weight=0.0)
    assert neighbor_sets[4] == set()
    # Every active edge (i, j) must be mutual
    for i, nbrs in enumerate(neighbor_sets):
        for j in nbrs:
            assert i in neighbor_sets[j]


def test_overlap_modes_anchor_alignment_and_degenerate_null() -> None:
    rng = np.random.default_rng(11)
    c_a = build_local_chart(_make_random_bundle(rng, n=12, dim=4, body_id="a"), k=3, metric="euclidean")
    c_b = build_local_chart(_make_random_bundle(rng, n=12, dim=4, body_id="b"), k=3, metric="euclidean")

    # Self-overlap must be exactly 1.0 for both jaccard and recall
    assert compute_local_overlap(c_a, c_a, mode="jaccard") == pytest.approx(1.0)
    assert compute_local_overlap(c_a, c_a, mode="recall") == pytest.approx(1.0)

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="Unsupported overlap mode"):
        compute_local_overlap(c_a, c_b, mode="dice")

    # Anchor ID mismatch must raise ValueError
    bad_bundle = EmbeddingBundle(
        body_id="bad",
        layer_name="l0",
        anchor_ids=np.arange(1, 13, dtype=np.int64),
        embeddings=rng.standard_normal((12, 4)),
    )
    c_bad = build_local_chart(bad_bundle, k=3, metric="euclidean")
    with pytest.raises(ValueError, match="mismatch"):
        compute_local_overlap(c_a, c_bad)
    with pytest.raises(ValueError, match="mismatch"):
        calibrate_pair(c_a, c_bad, n_permutations=10, seed=0)
    with pytest.raises(ValueError, match="mismatch"):
        calibrate_layer_matrix_max([c_a], [c_bad], n_permutations=10, seed=0)

    # Degenerate complete-graph case (k = N - 1): every permutation gives overlap == 1.0,
    # so null_std == 0 and 1 - null_mean == 0. Must return finite 0.0 without NaN/Inf.
    small_bundle = EmbeddingBundle(
        body_id="complete",
        layer_name="l0",
        anchor_ids=np.arange(4, dtype=np.int64),
        embeddings=rng.standard_normal((4, 3)),
    )
    complete_chart = build_local_chart(small_bundle, k=3, metric="euclidean")
    deg_res = calibrate_pair(complete_chart, complete_chart, n_permutations=20, seed=0)
    assert deg_res.raw_score == pytest.approx(1.0)
    assert deg_res.null_mean == pytest.approx(1.0)
    assert deg_res.null_std == pytest.approx(0.0)
    assert deg_res.calibrated_score == 0.0
    assert deg_res.z_score == 0.0
    assert math.isfinite(deg_res.z_score)


def test_consensus_validation_guards() -> None:
    rng = np.random.default_rng(55)
    c1 = build_local_chart(_make_random_bundle(rng, n=10, dim=4, body_id="same"), k=3, metric="euclidean")
    c2 = build_local_chart(_make_random_bundle(rng, n=10, dim=4, body_id="same"), k=3, metric="euclidean")
    c3 = build_local_chart(_make_random_bundle(rng, n=10, dim=4, body_id="other"), k=3, metric="euclidean")

    # Fewer than 2 charts
    with pytest.raises(ValueError, match="at least 2"):
        extract_consensus_ghost("w", [c1])

    # Duplicate source_id
    with pytest.raises(ValueError, match="unique source_id"):
        extract_consensus_ghost("w", [c1, c2])

    # Invalid min_agreement
    with pytest.raises(ValueError, match="min_agreement"):
        extract_consensus_ghost("w", [c1, c3], min_agreement=0.0)
    with pytest.raises(ValueError, match="min_agreement"):
        extract_consensus_ghost("w", [c1, c3], min_agreement=1.5)
