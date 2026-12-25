"""Verification test suite for Project Ghost M6.5 Instrument Upgrade (R6.5-1 to R6.5-4)."""

from __future__ import annotations

import ast
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from ghost.core.knn import build_local_chart
from ghost.core.types import EmbeddingBundle, GhostGraph, LocalChart
from ghost.eval import (
    GhostFingerprint,
    LayerSelectionResult,
    compute_ghost_fingerprint,
    compute_soft_consensus_matrix,
    select_best_ghost_layers,
    sweep_consensus_pareto,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. R6.5-1: LCC non-zero normalized Laplacian spectrum tests
# ---------------------------------------------------------------------------


def test_lcc_nonzero_laplacian_spectrum_and_none() -> None:
    """R6.5-1 & R6.5-4(1): Ring (N1=20) + isolated pair (N2=2) yields positive LCC Fiedler & spectrum."""
    n1, n2 = 20, 2
    n_total = n1 + n2
    anchor_ids = np.arange(n_total, dtype=np.int64)

    edges: list[list[int]] = []
    # 20-node cycle (0-1-...-19-0)
    for i in range(n1):
        j = (i + 1) % n1
        edges.append([i, j])
        edges.append([j, i])
    # Isolated 2-node pair (20-21)
    edges.append([20, 21])
    edges.append([21, 20])

    adj = np.asarray(edges, dtype=np.int64)
    weights = np.ones(adj.shape[0], dtype=np.float64)
    ghost = GhostGraph(
        world_id="toy_ring_plus_pair",
        anchor_ids=anchor_ids,
        source_ids=("b1", "b2"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.05,
        null_baseline_std=0.01,
        calibrated_alignment_score=0.80,
    )

    fp = compute_ghost_fingerprint(ghost, n_eigenvalues=8)
    assert fp.n_nodes == 22
    assert fp.n_connected_components == 2
    # Whole-graph Laplacian has two zero eigenvalues (one per connected component).
    assert fp.laplacian_spectrum[0] == pytest.approx(0.0, abs=1e-9)
    assert fp.laplacian_spectrum[1] == pytest.approx(0.0, abs=1e-9)

    # LCC is the 20-node ring with 20 undirected edges and strictly positive non-zero spectrum.
    assert fp.lcc_n_nodes == 20
    assert fp.lcc_n_edges == 20
    assert fp.lcc_fiedler_value > 1e-3
    assert len(fp.lcc_nonzero_laplacian_spectrum) == 8
    assert fp.lcc_nonzero_laplacian_spectrum[0] == pytest.approx(fp.lcc_fiedler_value, abs=1e-12)
    # Theoretical Fiedler value of normalized Laplacian on C_20 is 1 - cos(2*pi/20).
    expected_fiedler = 1.0 - math.cos(2.0 * math.pi / 20.0)
    assert fp.lcc_fiedler_value == pytest.approx(expected_fiedler, abs=1e-6)
    for val in fp.lcc_nonzero_laplacian_spectrum:
        assert math.isfinite(val)
        assert val > 0.0
    for a, b in zip(
        fp.lcc_nonzero_laplacian_spectrum[:-1], fp.lcc_nonzero_laplacian_spectrum[1:]
    ):
        assert a <= b + 1e-12

    # JSON round-trip preserves new LCC fields.
    restored = GhostFingerprint.from_json(fp.to_json())
    assert restored == fp

    # Legacy dict without M6.5 LCC keys still deserializes cleanly with defaults.
    legacy_payload = fp.to_dict()
    for new_key in (
        "lcc_n_nodes",
        "lcc_n_edges",
        "lcc_nonzero_laplacian_spectrum",
        "lcc_fiedler_value",
    ):
        legacy_payload.pop(new_key)
    legacy_fp = GhostFingerprint.from_dict(legacy_payload)
    assert legacy_fp.lcc_n_nodes == 0
    assert legacy_fp.lcc_n_edges == 0
    assert legacy_fp.lcc_nonzero_laplacian_spectrum == ()
    assert legacy_fp.lcc_fiedler_value == 0.0

    # ghost=None must safely return empty tuple and 0.0 without crashing.
    empty_fp = compute_ghost_fingerprint(None, n_eigenvalues=8)
    assert empty_fp.lcc_n_nodes == 0
    assert empty_fp.lcc_n_edges == 0
    assert empty_fp.lcc_nonzero_laplacian_spectrum == ()
    assert empty_fp.lcc_fiedler_value == 0.0
    assert GhostFingerprint.from_json(empty_fp.to_json()) == empty_fp


# ---------------------------------------------------------------------------
# 2. R6.5-2: Unsupervised best-layer selector & domain-agnosticism tests
# ---------------------------------------------------------------------------


def test_m65_modules_are_domain_agnostic() -> None:
    """R6.5-2 & R6.5-3: layer_selector.py and upgrade_viewer.py must never import ghost.worlds."""
    for rel in (
        "src/ghost/eval/layer_selector.py",
        "src/ghost/viz/upgrade_viewer.py",
    ):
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


def test_unsupervised_best_layer_selector_synthetic_and_no_gt() -> None:
    """R6.5-2 & R6.5-4(2): Automatically recovers clean middle layers without any GT argument."""
    sig = inspect.signature(select_best_ghost_layers)
    for param_name in sig.parameters:
        lowered = param_name.lower()
        assert "gt" not in lowered and "ground_truth" not in lowered, (
            f"Forbidden ground-truth parameter in select_best_ghost_layers: {param_name!r}"
        )

    rng = np.random.default_rng(2026)
    n_anchors = 40
    k = 6
    anchor_ids = np.arange(n_anchors, dtype=np.int64)
    angles = np.linspace(0.0, 2.0 * math.pi, n_anchors, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])

    # Orthogonal 2D rotation for Body B to confirm coordinate-free neighborhood invariance.
    rot = np.array([[math.cos(1.1), -math.sin(1.1)], [math.sin(1.1), math.cos(1.1)]])

    def _chart(body_id: str, layer_name: str, emb: np.ndarray) -> LocalChart:
        bundle = EmbeddingBundle(
            body_id=body_id,
            layer_name=layer_name,
            anchor_ids=anchor_ids,
            embeddings=emb,
        )
        return build_local_chart(bundle, k=k, metric="cosine", mutual_only=False)

    bodies_layer_charts = {
        "body_a": {
            "layer_0": _chart("body_a", "layer_0", rng.normal(size=(n_anchors, 6))),
            "layer_1": _chart(
                "body_a", "layer_1", ring + rng.normal(scale=0.03, size=ring.shape)
            ),
            "latent": _chart(
                "body_a", "latent", ring + rng.normal(scale=3.0, size=ring.shape)
            ),
        },
        "body_b": {
            "layer_0": _chart("body_b", "layer_0", rng.normal(size=(n_anchors, 6))),
            "layer_1": _chart(
                "body_b", "layer_1", (ring @ rot) + rng.normal(scale=0.03, size=ring.shape)
            ),
            "latent": _chart(
                "body_b", "latent", (ring @ rot) + rng.normal(scale=3.0, size=ring.shape)
            ),
        },
    }

    res = select_best_ghost_layers(
        bodies_layer_charts=bodies_layer_charts,
        n_permutations=40,
        seed=17,
        mode="jaccard",
    )
    assert isinstance(res, LayerSelectionResult)
    assert res.selected_layers == {"body_a": "layer_1", "body_b": "layer_1"}
    assert res.baseline_final_layers == {"body_a": "latent", "body_b": "latent"}
    assert res.mean_calibrated_alignment > 0.6
    assert res.alignment_gain > 0.3
    assert sum(res.body_reliability_weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(w >= 0.0 for w in res.body_reliability_weights.values())

    # 3-body case with 1 noisy body: noisy body must receive strictly lower reliability weight.
    bodies_3 = {
        **bodies_layer_charts,
        "body_noisy": {
            "layer_0": _chart("body_noisy", "layer_0", rng.normal(size=(n_anchors, 6))),
            "latent": _chart("body_noisy", "latent", rng.normal(size=(n_anchors, 6))),
        },
    }
    res_3 = select_best_ghost_layers(
        bodies_layer_charts=bodies_3,
        n_permutations=40,
        seed=23,
        mode="jaccard",
    )
    assert res_3.selected_layers["body_a"] == "layer_1"
    assert res_3.selected_layers["body_b"] == "layer_1"
    assert sum(res_3.body_reliability_weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert res_3.body_reliability_weights["body_noisy"] < res_3.body_reliability_weights["body_a"]
    assert res_3.body_reliability_weights["body_noisy"] < res_3.body_reliability_weights["body_b"]


# ---------------------------------------------------------------------------
# 3. R6.5-2: Calibration-weighted soft consensus behavior tests
# ---------------------------------------------------------------------------


def test_calibration_weighted_soft_consensus_behavior() -> None:
    """R6.5-2 & R6.5-4(3): body_weights=None matches legacy equal weights; skewed weights prioritize high-weight body."""
    rng = np.random.default_rng(99)
    n_anchors = 24
    k = 4
    anchor_ids = np.arange(n_anchors, dtype=np.int64)

    # Body 0 matches GT closely; Body 1 and Body 2 have distinct independent random geometries.
    gt_emb = rng.normal(size=(n_anchors, 4))
    gt_chart = build_local_chart(
        EmbeddingBundle("gt", "phase", anchor_ids, gt_emb), k=k, metric="cosine"
    )
    ch0 = build_local_chart(
        EmbeddingBundle("b0", "latent", anchor_ids, gt_emb + rng.normal(scale=0.02, size=gt_emb.shape)),
        k=k,
        metric="cosine",
    )
    ch1 = build_local_chart(
        EmbeddingBundle("b1", "latent", anchor_ids, rng.normal(size=(n_anchors, 4))),
        k=k,
        metric="cosine",
    )
    ch2 = build_local_chart(
        EmbeddingBundle("b2", "latent", anchor_ids, rng.normal(size=(n_anchors, 4))),
        k=k,
        metric="cosine",
    )
    charts = [ch0, ch1, ch2]

    # 1. body_weights=None must match explicit equal weights [1/3, 1/3, 1/3].
    for mode in ("mean_weight", "agreement_ratio"):
        for sym in ("mutual_min", "union_mean"):
            mat_none, ids_none = compute_soft_consensus_matrix(
                charts, mode=mode, symmetrize=sym, body_weights=None
            )
            mat_eq, ids_eq = compute_soft_consensus_matrix(
                charts, mode=mode, symmetrize=sym, body_weights=[1.0, 1.0, 1.0]
            )
            assert np.array_equal(ids_none, ids_eq)
            assert np.allclose(mat_none, mat_eq, atol=1e-12)

    # 2. Skewing weight heavily toward Body 0 prioritizes Body 0's (GT-aligned) edges.
    mat_b0_heavy, _ = compute_soft_consensus_matrix(
        charts, mode="agreement_ratio", symmetrize="union_mean", body_weights=[0.85, 0.10, 0.05]
    )
    mat_b1_heavy, _ = compute_soft_consensus_matrix(
        charts, mode="agreement_ratio", symmetrize="union_mean", body_weights=[0.05, 0.85, 0.10]
    )
    assert not np.allclose(mat_b0_heavy, mat_b1_heavy)

    thresholds = np.linspace(0.05, 0.95, 19)
    sweep_b0_heavy = sweep_consensus_pareto(
        charts=charts,
        gt_chart=gt_chart,
        thresholds=thresholds,
        mode="agreement_ratio",
        symmetrize="union_mean",
        body_weights=[0.85, 0.10, 0.05],
    )
    sweep_b1_heavy = sweep_consensus_pareto(
        charts=charts,
        gt_chart=gt_chart,
        thresholds=thresholds,
        mode="agreement_ratio",
        symmetrize="union_mean",
        body_weights=[0.05, 0.85, 0.10],
    )
    assert sweep_b0_heavy.best_f1_point.f1 > sweep_b1_heavy.best_f1_point.f1 + 0.2

    # 3. Invalid body_weights must raise ValueError.
    with pytest.raises(ValueError):
        compute_soft_consensus_matrix(charts, body_weights=[0.5, 0.5])
    with pytest.raises(ValueError):
        compute_soft_consensus_matrix(charts, body_weights=[-0.1, 0.6, 0.5])
    with pytest.raises(ValueError):
        compute_soft_consensus_matrix(charts, body_weights=[0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# 4. R6.5-3 & R6.5-4(4): exp02b_instrument_upgrade.py --quick E2E test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp02b_instrument_upgrade_quick_e2e(tmp_path: Path) -> None:
    """R6.5-3 & R6.5-4(4): --quick E2E run produces 2 PNGs (>10KB), HTML, and JSON."""
    from experiments.exp02b_instrument_upgrade import main as upgrade_main

    out_dir = tmp_path / "exp02b_quick"
    upgrade_main(["--output-dir", str(out_dir), "--quick"])

    fig1 = out_dir / "figures" / "01_layer_selection_ablation.png"
    fig2 = out_dir / "figures" / "02_lcc_nonzero_spectrum_comparison.png"
    html_report = out_dir / "report_upgrade.html"
    json_summary = out_dir / "summary_upgrade.json"

    for path in (fig1, fig2, html_report, json_summary):
        assert path.is_file(), f"Missing expected M6.5 artifact: {path}"

    assert fig1.stat().st_size > 10 * 1024
    assert fig2.stat().st_size > 10 * 1024

    html_text = html_report.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 2
    assert "Project Ghost" in html_text

    payload = json.loads(json_summary.read_text(encoding="utf-8"))
    assert set(payload["worlds"].keys()) == {"pendulum_uniform", "lorenz_chaos"}
    for w_key in ("pendulum_uniform", "lorenz_chaos"):
        w = payload["worlds"][w_key]
        assert set(w["ablation"].keys()) == {
            "final_equal",
            "best_layer_equal",
            "best_layer_weighted",
        }
        ls = w["layer_selection"]
        assert sum(ls["body_reliability_weights"].values()) == pytest.approx(1.0, abs=1e-6)
        assert "hard_ghost" in w["lcc_spectra"]
        assert "soft_best_f1_ghost" in w["lcc_spectra"]
        for g_key in ("hard_ghost", "soft_best_f1_ghost"):
            fp = w["lcc_spectra"][g_key]
            assert "lcc_fiedler_value" in fp
            assert "lcc_nonzero_laplacian_spectrum" in fp
