"""Verification test suite for Project Ghost M4.5 (Calibration Audit, R4.5-1 to R4.5-4)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.types import EmbeddingBundle, LocalChart
from ghost.eval import (
    ParetoSweepResult,
    compute_regime_density_stats,
    compute_soft_consensus_matrix,
    evaluate_ghost_against_ground_truth,
    sweep_consensus_pareto,
)
from ghost.worlds.pendulum import PendulumWorld

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _make_synthetic_charts(n: int = 30, k: int = 5) -> tuple[list[LocalChart], LocalChart]:
    rng = np.random.default_rng(77)
    anchor_ids = np.arange(n, dtype=np.int64)
    base = rng.normal(size=(n, 4))
    gt_bundle = EmbeddingBundle(
        body_id="gt",
        layer_name="phase",
        anchor_ids=anchor_ids,
        embeddings=base,
    )
    gt_chart = build_local_chart(gt_bundle, k=k, metric="euclidean")

    charts: list[LocalChart] = []
    for idx, noise in enumerate((0.15, 0.30, 0.45)):
        emb = base + rng.normal(scale=noise, size=base.shape)
        bundle = EmbeddingBundle(
            body_id=f"body_{idx}",
            layer_name="latent",
            anchor_ids=anchor_ids,
            embeddings=emb,
        )
        charts.append(build_local_chart(bundle, k=k, metric="cosine"))
    return charts, gt_chart


def test_pareto_module_is_domain_agnostic() -> None:
    """R4.5-1: src/ghost/eval/pareto.py must never import ghost.worlds."""
    pareto_path = _REPO_ROOT / "src" / "ghost" / "eval" / "pareto.py"
    tree = ast.parse(pareto_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("ghost.worlds")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("ghost.worlds")


def test_sample_anchors_unchanged_and_uniform_sampling_properties() -> None:
    """R4.5-2 & R4.5-4(1): sample_anchors stays deterministic 1:1:1; sample_uniform_anchors is uniform and non-1:1:1."""
    world = PendulumWorld()

    # 1. Existing sample_anchors determinism and 1:1:1 stratification remain intact.
    strat_a = world.sample_anchors(n=90, seed=42)
    strat_b = world.sample_anchors(n=90, seed=42)
    assert np.array_equal(strat_a.anchor_ids, strat_b.anchor_ids)
    assert np.array_equal(strat_a.metadata["theta"], strat_b.metadata["theta"])
    assert np.array_equal(strat_a.metadata["omega"], strat_b.metadata["omega"])
    assert np.array_equal(strat_a.metadata["regime"], strat_b.metadata["regime"])
    strat_regimes = [str(r) for r in strat_a.metadata["regime"]]
    assert strat_regimes.count("libration") == 30
    assert strat_regimes.count("separatrix") == 30
    assert strat_regimes.count("rotation") == 30

    # 2. Uniform sampling on [-pi, pi) x [-omega_max, omega_max].
    omega_max = 8.0
    unif_a = world.sample_uniform_anchors(n=1000, seed=3003, omega_max=omega_max)
    unif_b = world.sample_uniform_anchors(n=1000, seed=3003, omega_max=omega_max)
    assert np.array_equal(unif_a.metadata["theta"], unif_b.metadata["theta"])
    assert np.array_equal(unif_a.metadata["omega"], unif_b.metadata["omega"])

    theta = np.asarray(unif_a.metadata["theta"], dtype=np.float64)
    omega = np.asarray(unif_a.metadata["omega"], dtype=np.float64)
    assert bool(np.all(theta >= -math.pi))
    assert bool(np.all(theta < math.pi))
    assert bool(np.all(omega >= -omega_max))
    assert bool(np.all(omega <= omega_max))

    # Mean & std of uniform[-a, a] are ~0 and ~a/sqrt(3).
    assert abs(float(np.mean(theta))) < 0.25
    assert abs(float(np.mean(omega))) < 0.5
    assert abs(float(np.std(theta)) - math.pi / math.sqrt(3.0)) < 0.2
    assert abs(float(np.std(omega)) - omega_max / math.sqrt(3.0)) < 0.5

    # Regime proportions must NOT be 1:1:1; separatrix band has narrow phase-space area.
    unif_regimes = [str(r) for r in unif_a.metadata["regime"]]
    sep_ratio = unif_regimes.count("separatrix") / len(unif_regimes)
    lib_ratio = unif_regimes.count("libration") / len(unif_regimes)
    rot_ratio = unif_regimes.count("rotation") / len(unif_regimes)
    assert sep_ratio < 0.15
    assert lib_ratio > 0.25
    assert rot_ratio > 0.25

    with pytest.raises(ValueError):
        world.sample_uniform_anchors(n=10, seed=1, omega_max=0.0)


def test_soft_consensus_matrix_and_pareto_sweep_monotonicity() -> None:
    """R4.5-1 & R4.5-4(2): Monotonic n_edges, finite [0,1] metrics, and M4 hard-consensus consistency."""
    charts, gt_chart = _make_synthetic_charts(n=30, k=5)
    thresholds = np.linspace(0.0, 1.0, 21)

    for mode in ("mean_weight", "agreement_ratio"):
        for symmetrize in ("mutual_min", "union_mean"):
            mat, anchor_ids = compute_soft_consensus_matrix(
                charts, mode=mode, symmetrize=symmetrize
            )
            assert mat.shape == (30, 30)
            assert np.array_equal(anchor_ids, gt_chart.anchor_ids)
            assert np.allclose(mat, mat.T)
            assert np.all(np.diag(mat) == 0.0)
            assert bool(np.all((mat >= 0.0) & (mat <= 1.0)))

            res = sweep_consensus_pareto(
                charts=charts,
                gt_chart=gt_chart,
                thresholds=thresholds,
                mode=mode,
                symmetrize=symmetrize,
            )
            assert isinstance(res, ParetoSweepResult)
            assert len(res.points) == len(thresholds)
            assert len(res.body_metrics) == len(charts)

            edge_counts = [pt.n_edges for pt in res.points]
            for prev_e, next_e in zip(edge_counts[:-1], edge_counts[1:]):
                assert prev_e >= next_e

            for pt in res.points:
                for val in (pt.threshold, pt.precision, pt.recall, pt.f1):
                    assert math.isfinite(val)
                    assert 0.0 <= val <= 1.0

            assert res.best_f1_point in res.points
            assert res.best_f1_point.f1 == max(pt.f1 for pt in res.points)

    # Exact consistency check: agreement_ratio + mutual_min at tau=0.67 matches M4 extract_consensus_ghost.
    m4_consensus = extract_consensus_ghost(
        world_id="synthetic",
        charts=charts,
        min_agreement=0.67,
        mutual=True,
        n_permutations=20,
        seed=0,
    )
    m4_metrics = evaluate_ghost_against_ground_truth(m4_consensus.ghost, gt_chart)
    soft_at_m4 = sweep_consensus_pareto(
        charts=charts,
        gt_chart=gt_chart,
        thresholds=[0.67],
        mode="agreement_ratio",
        symmetrize="mutual_min",
    ).points[0]
    assert soft_at_m4.n_edges == int(m4_metrics["n_edges"])
    assert math.isclose(soft_at_m4.precision, m4_metrics["precision"], abs_tol=1e-12)
    assert math.isclose(soft_at_m4.recall, m4_metrics["recall"], abs_tol=1e-12)
    assert math.isclose(soft_at_m4.f1, m4_metrics["f1"], abs_tol=1e-12)

    # Anchor alignment mismatch must raise ValueError.
    mismatched_bundle = EmbeddingBundle(
        body_id="bad_body",
        layer_name="latent",
        anchor_ids=np.arange(1, 31, dtype=np.int64),
        embeddings=np.ones((30, 4), dtype=np.float64),
    )
    bad_chart = build_local_chart(mismatched_bundle, k=5, metric="euclidean")
    with pytest.raises(ValueError):
        compute_soft_consensus_matrix([charts[0], bad_chart])


def test_compute_regime_density_stats_distinguishes_dense_vs_sparse() -> None:
    """R4.5-2: Dense cluster has strictly smaller mean & median k-NN distance than sparse cluster."""
    rng = np.random.default_rng(123)
    dense_pts = rng.normal(loc=0.0, scale=0.05, size=(20, 2))
    sparse_pts = rng.normal(loc=10.0, scale=1.5, size=(20, 2))
    coords = np.vstack([dense_pts, sparse_pts])
    regimes = ["dense"] * 20 + ["sparse"] * 20

    stats = compute_regime_density_stats(coords, regimes=regimes, k=5, metric="euclidean")
    assert set(stats.keys()) == {"dense", "sparse"}
    assert stats["dense"]["n_nodes"] == 20
    assert stats["sparse"]["n_nodes"] == 20
    assert stats["dense"]["mean_knn_distance"] < stats["sparse"]["mean_knn_distance"] * 0.2
    assert stats["dense"]["median_knn_distance"] < stats["sparse"]["median_knn_distance"] * 0.2


@pytest.mark.slow
def test_exp01b_calibration_audit_quick_e2e(tmp_path: Path) -> None:
    """R4.5-3 & R4.5-4(3): End-to-end --quick execution produces 2 PNGs (>10KB), HTML, and JSON."""
    from experiments.exp01b_calibration_audit import main as audit_main

    out_dir = tmp_path / "exp01b_quick"
    audit_main(["--output-dir", str(out_dir), "--quick"])

    fig1 = out_dir / "figures" / "01_consensus_pareto_pr_curve.png"
    fig2 = out_dir / "figures" / "02_separatrix_density_control.png"
    html_report = out_dir / "report_calibration.html"
    json_summary = out_dir / "summary_calibration.json"

    for path in (fig1, fig2, html_report, json_summary):
        assert path.exists(), f"Missing expected artifact: {path}"

    assert fig1.stat().st_size > 10_000
    assert fig2.stat().st_size > 10_000

    html_text = html_report.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "M4.5 Calibration Audit Report" in html_text

    payload = json.loads(json_summary.read_text(encoding="utf-8"))
    assert set(payload["pareto_stratified"].keys()) == {
        "mean_weight__mutual_min",
        "mean_weight__union_mean",
        "agreement_ratio__mutual_min",
        "agreement_ratio__union_mean",
    }
    assert set(payload["density_control"].keys()) == {"stratified", "uniform"}
    for cond in ("stratified", "uniform"):
        assert "regime_breakdown" in payload["density_control"][cond]
        assert "density_stats" in payload["density_control"][cond]
