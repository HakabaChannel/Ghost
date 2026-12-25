"""Strict unit, AST, non-leakage, and end-to-end verification tests for M7C-3 (R7C3-1 .. R7C3-4)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.exp06_continuous_weight_diffusion import run_experiment
from ghost.core.types import BodyRegistryEntry, GhostGraph
from ghost.eval.metrics import compute_ghost_fingerprint
from ghost.genesis import (
    ConditionalWeightDiffusion,
    GhostConditioner,
    make_rewired_null_ghost,
    make_shuffled_null_ghost,
)
from ghost.viz import (
    plot_condition_space_and_rewired_separation,
    plot_continuous_manifold_pc12,
    plot_interp_four_condition_and_rewired_null,
    render_continuous_diffusion_html_report,
)

_NULL_GRAPHS_PATH = _REPO_ROOT / "src" / "ghost" / "genesis" / "null_graphs.py"


def _make_ring_ghost(
    *,
    n_nodes: int = 48,
    k_half: int = 3,
    seed: int = 0,
    calibrated_score: float = 0.0,
) -> GhostGraph:
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(n_nodes):
        for step in range(1, k_half + 1):
            for nb in ((i + step) % n_nodes, (i - step) % n_nodes):
                edges.append((i, nb))
                base_w = 0.95 - 0.15 * (step - 1)
                weights.append(float(np.clip(base_w + rng.normal(0.0, 0.02), 0.1, 1.5)))
    return GhostGraph(
        world_id="synthetic_ring_world",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("src_a", "src_b"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.08,
        null_baseline_std=0.02,
        calibrated_alignment_score=calibrated_score,
    )


def _make_clustered_ghost(
    *,
    n_nodes: int = 48,
    n_clusters: int = 6,
    seed: int = 100,
    calibrated_score: float = 0.0,
) -> GhostGraph:
    rng = np.random.default_rng(seed)
    cluster_size = n_nodes // n_clusters
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for c in range(n_clusters):
        start = c * cluster_size
        end = (c + 1) * cluster_size if c < n_clusters - 1 else n_nodes
        for i in range(start, end):
            for j in range(start, end):
                if i != j:
                    edges.append((i, j))
                    weights.append(float(np.clip(0.65 + rng.normal(0.0, 0.04), 0.1, 1.2)))
    for c in range(n_clusters):
        u = c * cluster_size
        v = ((c + 1) % n_clusters) * cluster_size + 1
        edges.append((u, v))
        weights.append(0.25)
        edges.append((v, u))
        weights.append(0.25)
    return GhostGraph(
        world_id="synthetic_clustered_world",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("src_x", "src_y"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.14,
        null_baseline_std=0.03,
        calibrated_alignment_score=calibrated_score,
    )


def test_rewired_null_ghost_destroys_topology_and_separates_conditioner() -> None:
    """Verify AST purity, graph invariants, clustering destruction, and GhostConditioner separation."""
    # 1. AST inspection: null_graphs.py must NEVER import ghost.worlds or scipy.
    source_text = _NULL_GRAPHS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                assert not name.startswith("ghost.worlds"), f"Forbidden import: {name}"
                assert not name.startswith("scipy"), f"Forbidden import: {name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("ghost.worlds"), f"Forbidden from-import: {mod}"
            assert not mod.startswith("scipy"), f"Forbidden from-import: {mod}"

    ring = _make_ring_ghost(seed=11, calibrated_score=0.0)
    clustered = _make_clustered_ghost(seed=22, calibrated_score=0.0)

    # Fit GhostConditioner on a small synthetic corpus of structured graphs.
    fit_graphs = [
        _make_ring_ghost(seed=s, calibrated_score=0.0) for s in range(1, 5)
    ] + [
        _make_clustered_ghost(seed=100 + s, calibrated_score=0.0) for s in range(1, 5)
    ]
    conditioner = GhostConditioner().fit(fit_graphs)

    for base_graph in (ring, clustered):
        fp_orig = compute_ghost_fingerprint(base_graph)
        c_orig = conditioner.transform(base_graph)

        shuf = make_shuffled_null_ghost(base_graph, seed=777)
        c_shuf = conditioner.transform(shuf)
        dist_shuf = float(np.linalg.norm(c_orig - c_shuf))
        assert dist_shuf < 1e-4, f"Expected isomorphic shuffled null distance < 1e-4, got {dist_shuf}"

        orig_adj = np.asarray(base_graph.adjacency_indices, dtype=np.int64)
        orig_out_deg = np.bincount(orig_adj[:, 0], minlength=base_graph.n_anchors)
        orig_in_deg = np.bincount(orig_adj[:, 1], minlength=base_graph.n_anchors)

        for mode in ("erdos_renyi", "degree_preserving"):
            rew_a = make_rewired_null_ghost(base_graph, seed=12345, mode=mode)
            rew_b = make_rewired_null_ghost(base_graph, seed=12345, mode=mode)
            rew_diff = make_rewired_null_ghost(base_graph, seed=54321, mode=mode)

            # Strict determinism for identical seed, variation for different seed.
            assert np.array_equal(rew_a.adjacency_indices, rew_b.adjacency_indices)
            assert np.allclose(rew_a.edge_weights, rew_b.edge_weights)
            assert not np.array_equal(rew_a.adjacency_indices, rew_diff.adjacency_indices)

            # Structural metadata, node count, edge count, and edge-weight multiset preservation.
            assert rew_a.world_id == base_graph.world_id
            assert np.array_equal(rew_a.anchor_ids, base_graph.anchor_ids)
            assert rew_a.source_ids == base_graph.source_ids
            assert rew_a.n_anchors == base_graph.n_anchors
            assert rew_a.n_edges == base_graph.n_edges
            assert np.allclose(np.sort(rew_a.edge_weights), np.sort(base_graph.edge_weights))

            # Zero self-loops and zero duplicate directed edges.
            adj = np.asarray(rew_a.adjacency_indices, dtype=np.int64)
            assert not bool(np.any(adj[:, 0] == adj[:, 1]))
            edge_tuples = {(int(u), int(v)) for u, v in adj}
            assert len(edge_tuples) == rew_a.n_edges

            if mode == "degree_preserving":
                out_deg = np.bincount(adj[:, 0], minlength=rew_a.n_anchors)
                in_deg = np.bincount(adj[:, 1], minlength=rew_a.n_anchors)
                assert np.array_equal(out_deg, orig_out_deg)
                assert np.array_equal(in_deg, orig_in_deg)

            # Significant clustering destruction and strong GhostConditioner separation.
            fp_rew = compute_ghost_fingerprint(rew_a)
            assert fp_rew.mean_clustering_coeff < fp_orig.mean_clustering_coeff - 0.15, (
                f"{mode}: clustering did not drop significantly "
                f"({fp_orig.mean_clustering_coeff:.4f} -> {fp_rew.mean_clustering_coeff:.4f})"
            )
            c_rew = conditioner.transform(rew_a)
            dist_rew = float(np.linalg.norm(c_orig - c_rew))
            assert dist_rew > 0.5, (
                f"{mode}: rewired null conditioner distance ({dist_rew:.4f}) must exceed 0.5"
            )
            assert dist_rew > dist_shuf + 0.5


@pytest.mark.slow
def test_exp06_continuous_weight_diffusion_quick_end_to_end(tmp_path: Path) -> None:
    """End-to-end quick run verifying non-leakage, 0-grad interior interpolation, and rewired null."""
    # Verify backward-compatible viz exports.
    assert callable(plot_continuous_manifold_pc12)
    assert callable(plot_interp_four_condition_and_rewired_null)
    assert callable(plot_condition_space_and_rewired_separation)
    assert callable(render_continuous_diffusion_html_report)

    out_dir = tmp_path / "exp06_out"
    reg_dir = tmp_path / "m7c3_corpus"

    summary = run_experiment(
        output_dir=out_dir,
        registry_dir=reg_dir,
        quick=True,
    )

    # 1. Verify all output artifacts exist and meet size/content checks.
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.html"
    model_path = out_dir / "weight_diffusion_model.pt"
    assert summary_path.is_file()
    assert report_path.is_file()
    assert model_path.is_file()

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["experiment"] == "exp06_continuous_weight_diffusion"
    assert loaded_summary["config"]["parameter_count"] == 6595

    expected_pngs = (
        "01_continuous_manifold_pc12.png",
        "02_interp_four_condition_and_rewired_null.png",
        "03_condition_space_and_rewired_separation.png",
    )
    for png_name in expected_pngs:
        png_path = out_dir / png_name
        assert png_path.is_file(), f"Missing PNG: {png_name}"
        assert png_path.stat().st_size > 10_000, (
            f"PNG {png_name} is too small ({png_path.stat().st_size} bytes)"
        )

    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 3

    # 2. Verify BodyRegistryEntry round-trip and STRICT NON-LEAKAGE of L=1.5 and rho=32.0.
    json_files = sorted(reg_dir.glob("*.json"))
    pt_files = sorted(reg_dir.glob("*.pt"))
    assert len(json_files) >= 12
    assert len(pt_files) == len(json_files)

    for jf in json_files:
        entry = BodyRegistryEntry.from_json(jf.read_text(encoding="utf-8"))
        assert Path(entry.weights_path).is_file()
        assert entry.metadata.get("parameter_count") == 6595
        world_key = entry.metadata.get("world_key")
        param_val = float(entry.metadata["param_value"])
        if world_key == "pendulum":
            assert not np.isclose(param_val, 1.5, atol=1e-6), "Leakage: L=1.5 found in corpus!"
        elif world_key == "lorenz":
            assert not np.isclose(param_val, 32.0, atol=1e-6), "Leakage: rho=32.0 found in corpus!"

    # Also confirm config grids contain neither L=1.5 nor rho=32.0.
    assert all(not np.isclose(v, 1.5, atol=1e-6) for v in summary["config"]["pendulum_L_train"])
    assert all(not np.isclose(v, 32.0, atol=1e-6) for v in summary["config"]["lorenz_rho_train"])

    # 3. Verify two-stage canonical neuron alignment forward equivalence.
    assert float(summary["alignment_diagnostics"]["max_forward_discrepancy"]) < 1e-4

    # 4. Verify unseen interior 0-grad interpolation causal control & oracle recovery.
    interp = summary["interpolation_evaluation"]
    for key, world_name in (("pendulum_L1p5", "pendulum"), ("lorenz_rho32", "lorenz")):
        block = interp[key]
        conds = block["conditions"]
        matched_lat = conds["matched_interp_zero_grad"]["layers"]["latent"]
        swapped_lat = conds["swapped_ghost_cond"]["layers"]["latent"]
        random_lat = conds["random_init"]["layers"]["latent"]
        oracle_lat = block["corpus_oracle_interp"]["layers"]["latent"]

        matched_ref = float(matched_lat["ref_ghost_calibrated_alignment"]["mean"])
        swapped_ref = float(swapped_lat["ref_ghost_calibrated_alignment"]["mean"])
        random_ref = float(random_lat["ref_ghost_calibrated_alignment"]["mean"])
        oracle_ref = float(oracle_lat["ref_ghost_calibrated_alignment"]["mean"])

        assert matched_ref > swapped_ref + 0.05, (
            f"{key}: matched_interp_ref ({matched_ref:.4f}) did not beat "
            f"swapped_ref ({swapped_ref:.4f}) by > 0.05"
        )
        assert matched_lat["any_collapsed"] is False
        assert float(matched_lat["effective_rank"]["mean"]) > 2.0

        min_l2 = float(conds["matched_interp_zero_grad"]["min_corpus_l2"]["mean"])
        div_l2 = float(conds["matched_interp_zero_grad"]["pairwise_seed_l2"]["mean"])
        assert min_l2 > 0.0, f"{key}: min_corpus_l2 must be > 0 (got {min_l2})"
        assert div_l2 > 0.0, f"{key}: pairwise_seed_l2 must be > 0 (got {div_l2})"

        if world_name == "pendulum":
            assert matched_ref > random_ref + 0.05, (
                f"{key}: matched_interp_ref ({matched_ref:.4f}) did not beat "
                f"random_ref ({random_ref:.4f}) by > 0.05"
            )
        else:
            assert matched_ref >= oracle_ref - 0.10, (
                f"{key}: matched_interp_ref ({matched_ref:.4f}) fell below "
                f"oracle_ref ({oracle_ref:.4f}) by > 0.10"
            )
            assert matched_ref >= 0.50, (
                f"{key}: matched_interp_ref ({matched_ref:.4f}) must be >= 0.50"
            )

    # 5. Verify topology-destroying rewired null separates far more than isomorphic shuffled null.
    sep = summary["condition_space_diagnostics"]["null_separation"]
    for key in ("pendulum_L1p5", "lorenz_rho32"):
        shuf_l2 = float(sep[key]["orig_vs_shuffled_cond_l2"])
        rew_l2 = float(sep[key]["orig_vs_rewired_er_cond_l2"])
        assert rew_l2 > shuf_l2 + 0.5, (
            f"{key}: rewired_cond_l2 ({rew_l2:.4f}) did not exceed "
            f"shuffled_cond_l2 ({shuf_l2:.4f}) + 0.5"
        )

    # 6. Verify ConditionalWeightDiffusion reload determinism.
    assert float(summary["diffusion_training"]["model_reload_max_abs_diff"]) < 1e-6
    reloaded = ConditionalWeightDiffusion.load(model_path)
    check_ghost = _make_ring_ghost(seed=99, calibrated_score=0.5)
    w_a = reloaded.sample_weights(check_ghost, seed=2026)
    w_b = reloaded.sample_weights(check_ghost, seed=2026)
    assert w_a.shape == (6595,)
    assert np.allclose(w_a, w_b, atol=1e-6)
