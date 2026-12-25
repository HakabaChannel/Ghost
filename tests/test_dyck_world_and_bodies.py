"""Contract, AST isolation, non-leak, causality, order-sensitivity, and body tests for Dyck-k / DFA (R2W5-A & R2W5-A.2)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DYCK_WORLD_DIR = REPO_ROOT / "src" / "ghost" / "worlds" / "dyck"
DYCK_BODY_DIR = REPO_ROOT / "src" / "ghost" / "bodies" / "dyck"
EXP11_SCRIPT = REPO_ROOT / "experiments" / "exp11_r2w5a_pilot.py"
EXP11_A2_SCRIPT = REPO_ROOT / "experiments" / "exp11_r2w5a2_resolution.py"


def _collect_imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _count_bare_asserts(py_path: Path) -> int:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))


def test_ast_isolation_and_no_bare_asserts() -> None:
    forbidden_world = {"torch", "scipy", "pickle", "matplotlib"}
    world_files = sorted(DYCK_WORLD_DIR.glob("*.py"))
    assert len(world_files) == 4
    for path in world_files:
        roots = _collect_imported_roots(path)
        assert not (roots & forbidden_world), f"Forbidden import in {path}: {roots & forbidden_world}"
        assert _count_bare_asserts(path) == 0, f"Bare assert found in {path}"

    body_files = sorted(DYCK_BODY_DIR.glob("*.py"))
    assert len(body_files) == 5
    for path in body_files + [EXP11_SCRIPT, EXP11_A2_SCRIPT]:
        roots = _collect_imported_roots(path)
        assert "pickle" not in roots, f"Forbidden pickle import in {path}"
        assert _count_bare_asserts(path) == 0, f"Bare assert found in {path}"


def test_import_ghost_bodies_does_not_load_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ghost.bodies; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.stdout.strip() == "False"


def test_dyck_params_validation() -> None:
    from ghost.worlds.dyck import DyckParams

    with pytest.raises(ValueError):
        DyckParams(mode="unknown_mode")
    with pytest.raises(ValueError):
        DyckParams(n_types=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DyckParams(n_types=1, max_depth=7)
    with pytest.raises(ValueError):
        DyckParams(n_types=5, max_depth=3)
    with pytest.raises(ValueError):
        DyckParams(mode="dyck_stack", n_types=2, max_depth=3)  # |V|=15 < 200
    with pytest.raises(ValueError):
        DyckParams(mode="dfa_ring_counter", n_types=2, counter_mod=3)  # 9 < 200
    with pytest.raises(ValueError):
        DyckParams(mode="dfa_stack_parity", n_types=2, max_depth=8)  # max_depth+1 > max_depth_slots
    with pytest.raises(ValueError):
        DyckParams(pool_size=0)


@pytest.mark.parametrize(
    "params",
    [
        dict(mode="dyck_stack", n_types=2, max_depth=7, seq_len=20, pool_size=400, world_seed=7),
        dict(mode="dfa_ring_counter", n_types=4, max_depth=4, counter_mod=4, seq_len=20, pool_size=400, world_seed=7),
        dict(mode="dfa_stack_parity", n_types=2, max_depth=6, parity_mod=2, seq_len=20, pool_size=400, world_seed=7),
    ],
)
def test_dyck_world_contract_connectivity_and_nonleak(params: dict) -> None:
    from ghost.core.types import GhostGraph, assert_disjoint_anchor_sets
    from ghost.eval.metrics import compute_ghost_fingerprint
    from ghost.worlds.dyck import DyckParams, DyckWorld
    from ghost.worlds.dyck.automaton import compute_state_distance_matrix
    from ghost.worlds.dyck.renderer import (
        render_flat_onehot_view,
        render_onehot_seq_view,
        render_pair_grid_view,
    )

    dp = DyckParams(**params)
    w1 = DyckWorld(dp)
    w2 = DyckWorld(dp)

    splits1 = w1.sample_disjoint_splits({"train": 160, "probe_train": 40, "eval": 40, "ghost": 160}, seed=11)
    splits2 = w2.sample_disjoint_splits({"train": 160, "probe_train": 40, "eval": 40, "ghost": 160}, seed=11)
    assert_disjoint_anchor_sets(splits1)
    assert w1.compute_string_overlap_rate(splits1) == 0.0
    assert np.array_equal(splits1["ghost"].anchor_ids, splits2["ghost"].anchor_ids)
    assert np.array_equal(w1.get_tokens(splits1["ghost"]), w2.get_tokens(splits2["ghost"]))

    ghost = splits1["ghost"]
    views = w1.render_views(ghost)
    assert set(views.keys()) == {"tokens", "onehot_seq", "pair_grid"}
    assert views["tokens"].modality == "tokens"
    assert views["tokens"].data.shape == (160, 20)
    assert views["tokens"].data.dtype == np.int64
    assert views["onehot_seq"].modality == "sequence"
    assert views["onehot_seq"].data.shape == (160, 20, 9)
    assert views["onehot_seq"].data.dtype == np.float32
    assert views["pair_grid"].modality == "image"
    assert views["pair_grid"].data.shape == (160, 10, 20, 20)
    assert views["pair_grid"].data.dtype == np.float32
    assert np.all(np.isfinite(views["onehot_seq"].data))
    assert np.all(np.isfinite(views["pair_grid"].data))

    flat_view = w1.render_flat_onehot_view(ghost)
    assert flat_view.data.shape == (160, 180)
    assert flat_view.data.dtype == np.float32

    # Non-leak check: renderers are pure functions of raw tokens only.
    raw_toks = w1.get_tokens(ghost)
    assert np.array_equal(views["onehot_seq"].data, render_onehot_seq_view(raw_toks, n_types=dp.n_types, max_k=dp.max_k))
    assert np.array_equal(views["pair_grid"].data, render_pair_grid_view(raw_toks, n_types=dp.n_types, max_k=dp.max_k))
    assert np.array_equal(flat_view.data, render_flat_onehot_view(raw_toks, n_types=dp.n_types, max_k=dp.max_k))

    targets = w1.render_targets(ghost)
    assert targets["stack_slots"].shape == (160, 8)
    assert int(targets["stack_slots"].min()) >= 0
    assert int(targets["stack_slots"].max()) <= 4

    # Connectivity & d0 == 0.0 on GT k=10 chart over ghost split.
    gt_chart = w1.ground_truth_chart(ghost, k=10)
    ham_chart = w1.surface_hamming_baseline_chart(ghost, k=10)
    assert not np.array_equal(gt_chart.neighbors, ham_chart.neighbors)

    edges = [
        (i, int(gt_chart.neighbors[i, j]))
        for i in range(gt_chart.n_anchors)
        for j in range(gt_chart.k)
    ]
    weights = [float(gt_chart.weights[i, j]) for i in range(gt_chart.n_anchors) for j in range(gt_chart.k)]
    gg = GhostGraph(
        world_id=w1.world_id,
        anchor_ids=ghost.anchor_ids,
        source_ids=(w1.world_id,),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )
    fp = compute_ghost_fingerprint(gg)
    assert fp.largest_component_ratio == 1.0
    assert fp.n_connected_components == 1
    deg = np.zeros(160, dtype=np.int64)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    assert float(np.mean(deg == 0)) == 0.0

    state_idxs = w1._pool.state_indices[ghost.anchor_ids]
    sdist = compute_state_distance_matrix(dp, list(w1._pool.states), state_idxs)
    d0 = sum(1 for u, v in edges if int(sdist[u, v]) == 0)
    assert d0 == 0


def test_dyck_bodies_contract_roundtrip_and_robustness(tmp_path: Path) -> None:
    from ghost.bodies import DyckGRUBody, DyckPairCNNBody, DyckTransformerBody
    from ghost.bodies.base import BaseBody
    from ghost.core.types import ObservationView
    from ghost.worlds.dyck import DyckParams, DyckWorld

    world = DyckWorld(DyckParams(mode="dyck_stack", n_types=2, max_depth=7, seq_len=20, pool_size=320))
    anchors = world.sample_anchors(32, seed=5)
    views = world.render_views(anchors)
    targets = world.render_targets(anchors)["stack_slots"]

    bodies = [
        (DyckTransformerBody(body_id="tf", init_seed=1), "tokens", ("block_1", "block_2", "block_3", "latent")),
        (DyckGRUBody(body_id="gru", init_seed=2), "onehot_seq", ("gru_1", "gru_2", "latent")),
        (DyckPairCNNBody(body_id="cnn", init_seed=3), "pair_grid", ("conv_1", "conv_2", "conv_3", "latent")),
    ]

    for body, vname, layers in bodies:
        assert isinstance(body, BaseBody)
        assert body.available_layers == layers
        spec = body.spec()
        assert spec.layer_dims["latent"] == 32
        assert set(spec.layer_dims.keys()) == set(layers)

        bundles = body.extract_embeddings(views[vname], layers)
        assert set(bundles.keys()) == set(layers)
        for lname in layers:
            assert bundles[lname].embeddings.shape == (32, spec.layer_dims[lname])
            assert np.all(np.isfinite(bundles[lname].embeddings))

        # 1-epoch smoke fit & safetensors roundtrip
        body.fit(views[vname], targets, seed=9, epochs=1, batch_size=16)
        preds_before = body.predict(views[vname])
        ckpt = tmp_path / f"{body.body_id}.safetensors"
        body.export_weights(ckpt)
        assert ckpt.exists()
        body.load_weights(ckpt)
        preds_after = body.predict(views[vname])
        assert np.array_equal(preds_before, preds_after)

        # Bad shape / modality rejection
        bad_view = ObservationView(
            view_name="bad",
            modality="numeric",
            anchor_ids=anchors.anchor_ids,
            data=np.zeros((32, 3), dtype=np.float32),
        )
        with pytest.raises(ValueError):
            body.extract_embeddings(bad_view, ["latent"])

    # Extreme scale stability check for float-input bodies
    ext_seq = ObservationView(
        view_name="onehot_seq",
        modality="sequence",
        anchor_ids=anchors.anchor_ids,
        data=np.full((32, 20, 9), 1e3, dtype=np.float32),
    )
    ext_grid = ObservationView(
        view_name="pair_grid",
        modality="image",
        anchor_ids=anchors.anchor_ids,
        data=np.full((32, 10, 20, 20), -1e3, dtype=np.float32),
    )
    assert np.all(np.isfinite(DyckGRUBody().extract_embeddings(ext_seq, ["latent"])["latent"].embeddings))
    assert np.all(np.isfinite(DyckPairCNNBody().extract_embeddings(ext_grid, ["latent"])["latent"].embeddings))

    # All-PAD stability check for Transformer
    pad_toks = ObservationView(
        view_name="tokens",
        modality="tokens",
        anchor_ids=anchors.anchor_ids,
        data=np.zeros((32, 20), dtype=np.int64),
    )
    assert np.all(np.isfinite(DyckTransformerBody().extract_embeddings(pad_toks, ["latent"])["latent"].embeddings))


def test_dyck_transformer_strict_causality() -> None:
    import torch

    from ghost.bodies import DyckTransformerBody

    body = DyckTransformerBody(body_id="tf_causal", init_seed=17)
    body._model.eval()

    rng = np.random.default_rng(123)
    tok_a = rng.integers(0, 9, size=(8, 20), dtype=np.int64)
    tok_b = tok_a.copy()
    cutoff = 11
    # Alter strictly future positions > cutoff
    tok_b[:, cutoff + 1 :] = (tok_b[:, cutoff + 1 :] + 3) % 9

    with torch.no_grad():
        h1_a, h2_a, h3_a = body._model.forward_hidden_states(torch.from_numpy(tok_a))
        h1_b, h2_b, h3_b = body._model.forward_hidden_states(torch.from_numpy(tok_b))

    for ha, hb in ((h1_a, h1_b), (h2_a, h2_b), (h3_a, h3_b)):
        prefix_diff = float(torch.max(torch.abs(ha[:, : cutoff + 1, :] - hb[:, : cutoff + 1, :])).item())
        future_diff = float(torch.max(torch.abs(ha[:, cutoff + 1 :, :] - hb[:, cutoff + 1 :, :])).item())
        assert prefix_diff < 1e-6, f"Causal leakage detected at prefix <= {cutoff}: {prefix_diff}"
        assert future_diff > 1e-3, f"Future positions unexpectedly unaffected: {future_diff}"

    # Also verify past positions DO influence later positions (non-trivial causal attention)
    tok_c = tok_a.copy()
    tok_c[:, 2] = (tok_c[:, 2] + 4) % 9
    with torch.no_grad():
        _, _, h3_c = body._model.forward_hidden_states(torch.from_numpy(tok_c))
    tail_diff = float(torch.max(torch.abs(h3_a[:, -1, :] - h3_c[:, -1, :])).item())
    assert tail_diff > 1e-4


def test_dyck_pair_cnn_order_sensitivity() -> None:
    from ghost.bodies import DyckPairCNNBody
    from ghost.core.types import ObservationView
    from ghost.worlds.dyck.renderer import render_pair_grid_view

    # Exact same multiset of tokens {1, 1, 2, 2, 3, 4} (plus PADs), different order / nesting:
    # seq_a: ( ) [ ] ( [  -> open stack [1, 2]
    # seq_b: [ ] ( ) [ (  -> open stack [2, 1]
    seq_a = np.zeros((1, 20), dtype=np.int64)
    seq_b = np.zeros((1, 20), dtype=np.int64)
    seq_a[0, 14:] = [1, 3, 2, 4, 1, 2]
    seq_b[0, 14:] = [2, 4, 1, 3, 2, 1]
    assert sorted(seq_a[0].tolist()) == sorted(seq_b[0].tolist())

    grid_pair = render_pair_grid_view(np.concatenate([seq_a, seq_b], axis=0), n_types=2, max_k=4)
    view = ObservationView(
        view_name="pair_grid",
        modality="image",
        anchor_ids=np.array([0, 1], dtype=np.int64),
        data=grid_pair,
    )
    body = DyckPairCNNBody(body_id="cnn_order", init_seed=23)
    bundles = body.extract_embeddings(view, ["conv_3", "latent"])
    lat = bundles["latent"].embeddings
    c3 = bundles["conv_3"].embeddings
    lat_diff = float(np.linalg.norm(lat[0] - lat[1]))
    c3_diff = float(np.linalg.norm(c3[0] - c3[1]))
    assert lat_diff > 1e-2, f"PairCNN latent failed order sensitivity (l2_diff={lat_diff})"
    assert c3_diff > 1e-2, f"PairCNN conv_3 failed order sensitivity (l2_diff={c3_diff})"


@pytest.mark.slow
def test_exp11_quick_smoke_subprocess(tmp_path: Path) -> None:
    out_dir = tmp_path / "quick_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(EXP11_SCRIPT),
            "--quick",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    assert (out_dir / "r2w5a_pilot_diagnostics.json").exists()
    assert proc.returncode == 0


@pytest.mark.slow
def test_exp11_r2w5a2_quick_smoke_subprocess(tmp_path: Path) -> None:
    out_dir = tmp_path / "quick_a2_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(EXP11_A2_SCRIPT),
            "--quick",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    assert (out_dir / "r2w5a2_resolution_diagnostics.json").exists()
    assert proc.returncode == 0
