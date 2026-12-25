"""Verification tests for M4 evaluation metrics, fingerprints, probes, viz, and exp01 (R4-6)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ghost.bodies import load_body_registry_entry
from ghost.core.knn import build_local_chart
from ghost.core.types import EmbeddingBundle, GhostGraph
from ghost.eval import (
    GhostFingerprint,
    compute_ghost_fingerprint,
    compute_regime_breakdown,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
    linear_cka,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Linear CKA mathematical property tests
# ---------------------------------------------------------------------------


def test_linear_cka_mathematical_properties() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 16))

    # Identical matrix -> 1.0
    assert math.isclose(linear_cka(x, x), 1.0, abs_tol=1e-10)

    # Orthogonal rotation invariance -> 1.0
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    x_rot = x @ q
    assert math.isclose(linear_cka(x, x_rot), 1.0, abs_tol=1e-10)

    # Isotropic scaling and translation invariance -> 1.0
    x_scaled_shifted = 7.5 * x + rng.normal(size=(1, 16)) * 100.0
    assert math.isclose(linear_cka(x, x_scaled_shifted), 1.0, abs_tol=1e-10)

    # Independent high-N random matrices -> low CKA in [0, 1]
    x_big = rng.normal(size=(400, 12))
    y_big = rng.normal(size=(400, 12))
    rand_cka = linear_cka(x_big, y_big)
    assert 0.0 <= rand_cka < 0.15

    # Zero-variance / constant matrices -> safe 0.0 (no NaN/Inf)
    const_mat = np.full((80, 10), 3.14, dtype=np.float64)
    zeros_mat = np.zeros((80, 10), dtype=np.float64)
    for res in (
        linear_cka(x, const_mat),
        linear_cka(const_mat, x),
        linear_cka(zeros_mat, zeros_mat),
    ):
        assert math.isfinite(res)
        assert res == 0.0


# ---------------------------------------------------------------------------
# 2. Ground-truth purity & GhostFingerprint tests
# ---------------------------------------------------------------------------


def test_evaluate_against_ground_truth_and_none() -> None:
    rng = np.random.default_rng(7)
    anchor_ids = np.arange(20, dtype=np.int64)
    coords = rng.normal(size=(20, 4))
    bundle = EmbeddingBundle(
        body_id="gt_src", layer_name="latent", anchor_ids=anchor_ids, embeddings=coords
    )
    gt_chart = build_local_chart(bundle, k=4, metric="euclidean")

    # Identical chart -> P=R=F1=1.0
    perfect = evaluate_chart_against_ground_truth(gt_chart, gt_chart)
    assert math.isclose(perfect["precision"], 1.0, abs_tol=1e-12)
    assert math.isclose(perfect["recall"], 1.0, abs_tol=1e-12)
    assert math.isclose(perfect["f1"], 1.0, abs_tol=1e-12)
    assert perfect["n_edges"] == 80

    # GhostGraph = None -> safe zeros
    empty_res = evaluate_ghost_against_ground_truth(None, gt_chart)
    assert empty_res == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n_edges": 0}


def test_compute_ghost_fingerprint_valid_and_none() -> None:
    # Build a 6-node graph with a 4-node triangle-rich component + 2-node edge component.
    anchor_ids = np.arange(6, dtype=np.int64)
    directed_edges = np.array(
        [
            [0, 1], [1, 0],
            [1, 2], [2, 1],
            [0, 2], [2, 0],
            [2, 3], [3, 2],
            [4, 5], [5, 4],
        ],
        dtype=np.int64,
    )
    edge_weights = np.array([1.0, 1.0, 0.8, 0.8, 0.9, 0.9, 0.7, 0.7, 0.67, 0.67])
    ghost = GhostGraph(
        world_id="toy_world",
        anchor_ids=anchor_ids,
        source_ids=("b1", "b2", "b3"),
        adjacency_indices=directed_edges,
        edge_weights=edge_weights,
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=0.75,
    )

    fp = compute_ghost_fingerprint(ghost, n_eigenvalues=8)
    assert isinstance(fp, GhostFingerprint)
    assert fp.n_nodes == 6
    assert fp.n_edges == 5
    assert fp.n_connected_components == 2
    assert math.isclose(fp.largest_component_ratio, 4.0 / 6.0, abs_tol=1e-12)
    assert 0.0 <= fp.mean_clustering_coeff <= 1.0
    assert fp.mean_clustering_coeff > 0.0  # triangle (0, 1, 2) exists
    assert len(fp.laplacian_spectrum) == 6  # min(8, 6)
    assert all(math.isfinite(v) for v in fp.laplacian_spectrum)
    # Spectrum must be ascending and within [0, 2].
    for a, b in zip(fp.laplacian_spectrum[:-1], fp.laplacian_spectrum[1:]):
        assert a <= b + 1e-12
    assert fp.laplacian_spectrum[0] == pytest.approx(0.0, abs=1e-9)
    assert fp.laplacian_spectrum[1] == pytest.approx(0.0, abs=1e-9)  # 2 components
    assert fp.laplacian_spectrum[2] > 1e-6

    # JSON round-trip
    restored = GhostFingerprint.from_json(fp.to_json())
    assert restored == fp

    # Regime breakdown sanity check
    regimes = ["alpha", "alpha", "alpha", "alpha", "beta", "beta"]
    rb = compute_regime_breakdown(ghost, regimes, n_nodes=6)
    assert rb["alpha"]["n_nodes"] == 4
    assert rb["beta"]["n_nodes"] == 2
    assert rb["beta"]["mean_degree"] == pytest.approx(1.0)
    assert rb["beta"]["isolated_node_ratio"] == pytest.approx(0.0)

    # ghost=None -> safe empty fingerprint with finite values
    empty_fp = compute_ghost_fingerprint(None, n_eigenvalues=8)
    assert empty_fp.n_nodes == 0
    assert empty_fp.n_edges == 0
    assert empty_fp.laplacian_spectrum == ()
    assert math.isfinite(empty_fp.density)
    assert math.isfinite(empty_fp.mean_clustering_coeff)
    assert GhostFingerprint.from_json(empty_fp.to_json()) == empty_fp

    # regime breakdown with ghost=None -> isolated_node_ratio == 1.0
    rb_none = compute_regime_breakdown(None, regimes, n_nodes=6)
    assert rb_none["alpha"]["isolated_node_ratio"] == pytest.approx(1.0)
    assert rb_none["beta"]["mean_degree"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. Domain-agnostic AST boundary test for eval/
# ---------------------------------------------------------------------------


def test_eval_modules_do_not_import_worlds() -> None:
    for rel in ("src/ghost/eval/metrics.py", "src/ghost/eval/probes.py"):
        src_path = _REPO_ROOT / rel
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("ghost.worlds"), (
                        f"Forbidden world import in {rel}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("ghost.worlds"), (
                    f"Forbidden world import in {rel}: {mod}"
                )


# ---------------------------------------------------------------------------
# 4. Lightweight end-to-end exp01 test
# ---------------------------------------------------------------------------


def _load_exp01_module():
    exp_path = _REPO_ROOT / "experiments" / "exp01_pendulum_ghost.py"
    spec = importlib.util.spec_from_file_location("exp01_pendulum_ghost", exp_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_exp01_quick_end_to_end(tmp_path: Path) -> None:
    exp01 = _load_exp01_module()
    out_dir = tmp_path / "exp01_pendulum"
    summary = exp01.run_experiment(
        output_dir=out_dir,
        artifacts_root=tmp_path,
        quick=True,
    )

    # 1. All 4 PNG figures exist and are > 10 KB each.
    expected_pngs = [
        "01_untrained_vs_trained_alignment.png",
        "02_layer_convergence_heatmaps.png",
        "03_phase_space_ghost_map.png",
        "04_purity_and_regime_breakdown.png",
    ]
    for name in expected_pngs:
        p = out_dir / name
        assert p.is_file(), f"Missing PNG: {p}"
        assert p.stat().st_size > 10 * 1024, (
            f"PNG {name} too small: {p.stat().st_size} bytes"
        )

    # 2. report.html exists and embeds all 4 Base64 PNGs.
    report_html = out_dir / "report.html"
    assert report_html.is_file()
    html_text = report_html.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4

    # 3. summary.json & atlas JSON exist and are valid JSON.
    summary_json = out_dir / "summary.json"
    assert summary_json.is_file()
    loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded_summary["world_id"] == "pendulum_nonlinear_v1"

    atlas_json = tmp_path / "atlases" / "pendulum_v1_atlas.json"
    assert atlas_json.is_file()
    loaded_atlas = json.loads(atlas_json.read_text(encoding="utf-8"))
    assert loaded_atlas["atlas_id"] == "pendulum_v1_atlas"
    assert loaded_atlas["ghost_present"] is True

    # 4. body_registry has .pt and .json for all 3 bodies and round-trips cleanly.
    registry_dir = tmp_path / "body_registry"
    for body_id in ("body_numeric_mlp", "body_vision_cnn", "body_history_seq"):
        pt_file = registry_dir / f"{body_id}.pt"
        json_file = registry_dir / f"{body_id}.json"
        assert pt_file.is_file(), f"Missing weights: {pt_file}"
        assert pt_file.stat().st_size > 0
        assert json_file.is_file(), f"Missing registry entry: {json_file}"
        entry = load_body_registry_entry(json_file)
        assert entry.body_spec.body_id == body_id

    # 5. Automated Birth-of-the-Ghost verification: trained calibrated alignment rises clearly.
    untrained_cal = summary["untrained_probe"]["mean_calibrated_alignment"]
    trained_cal = summary["trained_probe"]["mean_calibrated_alignment"]
    assert trained_cal > untrained_cal + 0.05, (
        f"Expected trained calibrated alignment ({trained_cal:.4f}) to clearly exceed "
        f"untrained ({untrained_cal:.4f})."
    )
    assert summary["trained_probe"]["fingerprint"]["n_edges"] > 0
