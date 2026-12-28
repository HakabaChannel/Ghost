"""Contract, AST isolation, non-leak, group algebra, sheaf, and body tests for FiniteGroupWorld (W6-A)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUP_WORLD_DIR = REPO_ROOT / "src" / "ghost" / "worlds" / "group"
GROUP_BODY_DIR = REPO_ROOT / "src" / "ghost" / "bodies" / "group"
EXP15_SCRIPT = REPO_ROOT / "experiments" / "exp15_w6a_pilot.py"
EXP15_W6A2_SCRIPT = REPO_ROOT / "experiments" / "exp15_w6a2_resolution.py"
EXP15_W6A3_SCRIPT = REPO_ROOT / "experiments" / "exp15_w6a3_dihedral_ood.py"
EXP15_MAIN_SCRIPT = REPO_ROOT / "experiments" / "exp15_group_ood_and_exec.py"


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
    world_files = sorted(GROUP_WORLD_DIR.glob("*.py"))
    assert len(world_files) == 4
    for path in world_files:
        roots = _collect_imported_roots(path)
        assert not (roots & forbidden_world), f"Forbidden import in {path}: {roots & forbidden_world}"
        assert _count_bare_asserts(path) == 0, f"Bare assert found in {path}"

    body_files = sorted(GROUP_BODY_DIR.glob("*.py"))
    assert len(body_files) == 5
    for path in body_files + [EXP15_SCRIPT, EXP15_W6A2_SCRIPT, EXP15_W6A3_SCRIPT, EXP15_MAIN_SCRIPT]:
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


def test_group_params_validation() -> None:
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    with pytest.raises(ValueError):
        FiniteGroupParams(group_family="invalid_group")
    with pytest.raises(ValueError):
        FiniteGroupParams(order_n=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FiniteGroupParams(order_n=2)
    with pytest.raises(ValueError):
        FiniteGroupParams(group_family="dihedral", order_n=10, extra_rot_step=5)
    with pytest.raises(ValueError):
        FiniteGroupParams(group_family="symmetric_s4", extra_rot_step=2)
    with pytest.raises(ValueError):
        FiniteGroupParams(group_family="dihedral", order_n=80, extra_rot_step=11, max_vocab=5)
    with pytest.raises(ValueError):
        FiniteGroupParams(pool_size=0)
    # seq_len=16 cannot reach all 160 states of D_80 with default generators {r, r^-1, s} (diam=41).
    with pytest.raises(ValueError, match="Increase seq_len"):
        FiniteGroupWorld(
            FiniteGroupParams(group_family="dihedral", order_n=80, seq_len=16, pool_size=320)
        )


@pytest.mark.parametrize(
    "params,expected_order,expected_n_ghost",
    [
        (dict(group_family="dihedral", order_n=80, extra_rot_step=11, seq_len=16, pool_size=400), 160, 160),
        (dict(group_family="dihedral", order_n=80, extra_rot_step=None, seq_len=44, pool_size=400), 160, 160),
        (dict(group_family="dihedral_abelian_prism", order_n=80, extra_rot_step=None, seq_len=44, pool_size=400), 160, 160),
        (dict(group_family="cyclic", order_n=160, extra_rot_step=None, seq_len=84, pool_size=400), 160, 160),
        (dict(group_family="symmetric_s4", seq_len=16, pool_size=240), 24, 24),
        (dict(group_family="symmetric_s4_cyclic", cyclic_order=7, seq_len=16, pool_size=400), 168, 160),
        (dict(group_family="symmetric_s5", seq_len=16, pool_size=360), 120, 120),
    ],
)
def test_group_world_contract_connectivity_nonleak_and_transitions(
    params: dict, expected_order: int, expected_n_ghost: int
) -> None:
    from ghost.core.types import GhostGraph, assert_disjoint_anchor_sets
    from ghost.eval.metrics import compute_ghost_fingerprint
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld
    from ghost.worlds.group.renderer import (
        render_flat_onehot_view,
        render_onehot_seq_view,
        render_pair_grid_view,
    )

    gp = FiniteGroupParams(**params)
    w1 = FiniteGroupWorld(gp)
    w2 = FiniteGroupWorld(gp)

    assert w1.n_total_states == expected_order
    assert w1.n_ghost_reserve == expected_n_ghost

    n_rem = gp.pool_size - expected_n_ghost
    sz_tr = max(1, n_rem // 2)
    sz_pr = max(1, n_rem // 4)
    sz_ev = max(1, n_rem - sz_tr - sz_pr)
    splits1 = w1.sample_disjoint_splits(
        {"ghost": expected_n_ghost, "train": sz_tr, "probe_train": sz_pr, "eval": sz_ev},
        seed=17,
    )
    splits2 = w2.sample_disjoint_splits(
        {"ghost": expected_n_ghost, "train": sz_tr, "probe_train": sz_pr, "eval": sz_ev},
        seed=17,
    )
    assert_disjoint_anchor_sets(splits1)
    assert w1.compute_string_overlap_rate(splits1) == 0.0
    assert np.array_equal(splits1["ghost"].anchor_ids, splits2["ghost"].anchor_ids)
    assert np.array_equal(w1.get_tokens(splits1["ghost"]), w2.get_tokens(splits2["ghost"]))

    ghost = splits1["ghost"]
    views = w1.render_views(ghost)
    assert set(views.keys()) == {"tokens", "onehot_seq", "pair_grid"}
    assert views["tokens"].modality == "tokens"
    assert views["tokens"].data.shape == (expected_n_ghost, gp.seq_len)
    assert views["tokens"].data.dtype == np.int64
    assert views["onehot_seq"].modality == "sequence"
    assert views["onehot_seq"].data.shape == (expected_n_ghost, gp.seq_len, gp.max_vocab)
    assert views["onehot_seq"].data.dtype == np.float32
    assert views["pair_grid"].modality == "image"
    assert views["pair_grid"].data.shape == (expected_n_ghost, gp.max_vocab + 3, gp.seq_len, gp.seq_len)
    assert views["pair_grid"].data.dtype == np.float32
    assert np.all(np.isfinite(views["onehot_seq"].data))
    assert np.all(np.isfinite(views["pair_grid"].data))

    flat_view = w1.render_flat_onehot_view(ghost)
    assert flat_view.data.shape == (expected_n_ghost, gp.seq_len * gp.max_vocab)

    # Non-leak check: renderers are pure functions of raw tokens only.
    raw_toks = w1.get_tokens(ghost)
    assert np.array_equal(views["onehot_seq"].data, render_onehot_seq_view(raw_toks, max_vocab=gp.max_vocab))
    assert np.array_equal(views["pair_grid"].data, render_pair_grid_view(raw_toks, max_vocab=gp.max_vocab))
    assert np.array_equal(flat_view.data, render_flat_onehot_view(raw_toks, max_vocab=gp.max_vocab))

    # Exact transition contract check: g_next == multiply(g_t, gen[action]) for every step.
    trans = w1.render_transitions(ghost)
    assert trans["n_states"] == expected_order
    assert len(trans["action_labels"]) == gp.n_generators
    assert trans["state_t"].shape[0] > 0
    assert np.array_equal(w1.mul_table[trans["state_t"], trans["action"]], trans["state_next"])
    uniq = trans["unique_transitions"]
    assert uniq.ndim == 2 and uniq.shape[1] == 3
    assert np.array_equal(w1.mul_table[uniq[:, 0], uniq[:, 1]], uniq[:, 2])

    # Targets contract.
    targets = w1.render_targets(ghost)
    assert "group_element" in targets
    assert targets["group_element"].shape == (expected_n_ghost,)
    assert int(targets["group_element"].min()) >= 0
    assert int(targets["group_element"].max()) < expected_order
    if gp.group_family in ("dihedral", "dihedral_abelian_prism"):
        assert "rot_k" in targets and "flip_f" in targets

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
    deg = np.zeros(expected_n_ghost, dtype=np.int64)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    assert float(np.mean(deg == 0)) == 0.0

    sdist = w1.get_state_distance_matrix(ghost)
    d0 = sum(1 for u, v in edges if int(sdist[u, v]) == 0)
    assert d0 == 0


def test_dihedral_vs_abelian_prism_undirected_isomorphism_and_commutation() -> None:
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    d80 = FiniteGroupWorld(FiniteGroupParams(group_family="dihedral", order_n=80, seq_len=44, pool_size=240))
    prism = FiniteGroupWorld(
        FiniteGroupParams(group_family="dihedral_abelian_prism", order_n=80, seq_len=44, pool_size=240)
    )
    # Check full all-pairs undirected Cayley distance matrices are identical (undirected isomorphism).
    assert np.array_equal(d80._pool.dist_matrix, prism._pool.dist_matrix)

    # Non-abelian check: r * s != s * r in D_80 (actions: 0=r, 2=s).
    rs_d = int(d80.mul_table[int(d80.mul_table[0, 0]), 2])
    sr_d = int(d80.mul_table[int(d80.mul_table[0, 2]), 0])
    assert rs_d != sr_d

    # Abelian check: a * b == b * a everywhere in Z_80 x Z_2.
    for g in range(prism.n_total_states):
        ab = int(prism.mul_table[int(prism.mul_table[g, 0]), 2])
        ba = int(prism.mul_table[int(prism.mul_table[g, 2]), 0])
        assert ab == ba


def test_group_bodies_contract_roundtrip_and_robustness(tmp_path: Path) -> None:
    from ghost.bodies import GroupGRUBody, GroupPairCNNBody, GroupTransformerBody
    from ghost.bodies.base import BaseBody
    from ghost.core.types import ObservationView
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    world = FiniteGroupWorld(
        FiniteGroupParams(group_family="symmetric_s4", seq_len=16, pool_size=120, world_seed=5)
    )
    anchors = world.sample_anchors(32, seed=9)
    views = world.render_views(anchors)
    targets = world.render_targets(anchors)["group_element"]
    n_classes = world.n_total_states

    bodies = [
        (
            GroupTransformerBody(body_id="gtf", n_classes=n_classes, init_seed=1),
            "tokens",
            ("block_1", "block_2", "block_3", "latent"),
        ),
        (
            GroupGRUBody(body_id="ggru", n_classes=n_classes, init_seed=2),
            "onehot_seq",
            ("gru_1", "gru_2", "latent"),
        ),
        (
            GroupPairCNNBody(body_id="gcnn", n_classes=n_classes, init_seed=3),
            "pair_grid",
            ("conv_1", "conv_2", "conv_3", "latent"),
        ),
    ]

    for body, view_name, exp_layers in bodies:
        assert isinstance(body, BaseBody)
        assert body.available_layers == exp_layers
        spec = body.spec()
        assert spec.body_id == body.body_id
        assert spec.hyperparams["parameter_count"] > 0

        report = body.fit(views[view_name], targets, seed=11, epochs=2, batch_size=16)
        assert np.isfinite(report["final_train_epoch_loss"])
        assert report["hyperparams"]["optimizer"] == "AdamW"
        assert report["hyperparams"]["betas"] == [0.9, 0.999]
        assert report["hyperparams"]["eps"] == 1e-8

        cont_report = body.continue_fit(views[view_name], targets, seed=12, epochs=1, batch_size=16)
        assert np.isfinite(cont_report["final_train_epoch_loss"])

        preds1 = body.predict(views[view_name])
        assert preds1.shape == (32,)
        assert preds1.dtype == np.int64
        assert int(preds1.min()) >= 0 and int(preds1.max()) < n_classes

        embs1 = body.extract_embeddings(views[view_name], exp_layers)
        assert set(embs1.keys()) == set(exp_layers)
        for lname, bundle in embs1.items():
            assert bundle.embeddings.shape == (32, spec.layer_dims[lname])
            assert np.all(np.isfinite(bundle.embeddings))

        # Exact safetensors roundtrip.
        w_path = tmp_path / f"{body.body_id}.safetensors"
        body.export_weights(w_path)
        body.load_weights(w_path)
        embs2 = body.extract_embeddings(views[view_name], ("latent",))
        assert float(np.max(np.abs(embs1["latent"].embeddings - embs2["latent"].embeddings))) == 0.0

        # Invalid modality / targets rejected explicitly.
        wrong_view_name = "pair_grid" if view_name != "pair_grid" else "tokens"
        with pytest.raises(ValueError):
            body.predict(views[wrong_view_name])
        bad_targets = targets.copy()
        bad_targets[0] = n_classes
        with pytest.raises(ValueError):
            body.fit(views[view_name], bad_targets, seed=1)
        if view_name != "tokens":
            nan_data = views[view_name].data.copy()
            nan_data[0] = np.nan
            with pytest.raises(ValueError):
                ObservationView(
                    view_name=view_name,
                    modality=views[view_name].modality,
                    anchor_ids=anchors.anchor_ids,
                    data=nan_data,
                )
            ext_data = np.full_like(views[view_name].data, 1e3, dtype=np.float32)
            ext_view = ObservationView(
                view_name=view_name,
                modality=views[view_name].modality,
                anchor_ids=anchors.anchor_ids,
                data=ext_data,
            )
            ext_embs = body.extract_embeddings(ext_view, ("latent",))
            assert np.all(np.isfinite(ext_embs["latent"].embeddings))


def test_group_sheaf_mode1_exact_rollout_and_commutator() -> None:
    from ghost.core import build_action_typed_transition_sheaf
    from ghost.substrate import ActionTransportConfig, ActionTypedSheafExecutor
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    world = FiniteGroupWorld(
        FiniteGroupParams(group_family="symmetric_s4", seq_len=16, pool_size=400, world_seed=42)
    )
    splits = world.sample_disjoint_splits(
        {"ghost_pool": 200, "train": 80, "probe_train": 60, "eval": 60},
        seed=42,
    )
    trans = world.render_transitions(splits["ghost_pool"])
    d = world.n_total_states
    sheaf = build_action_typed_transition_sheaf(
        world.world_id,
        np.arange(d, dtype=np.int64),
        trans["unique_transitions"],
        trans["action_labels"],
        stalk_dim=d,
        transport_kind="householder",
        n_householder=d,
        seed=42,
    )
    assert sheaf.commutator_norm() > 1.0

    ex = ActionTypedSheafExecutor(
        sheaf,
        config=ActionTransportConfig(stalk_dim=d, transport_mode="householder"),
        seed=42,
    )
    eval_toks = world.get_tokens(splits["eval"])
    eval_actions = np.where(eval_toks == 0, -1, eval_toks - 1).astype(np.int64)
    eval_init = np.zeros(eval_toks.shape[0], dtype=np.int64)
    y_eval = world.render_targets(splits["eval"])["group_element"]
    res = ex.predict_mode1_from_actions(eval_init, eval_actions)
    preds = res.predicted_anchor_indices.detach().cpu().numpy().astype(np.int64)
    assert float(np.mean(preds == y_eval)) == 1.0


@pytest.mark.parametrize(
    "group_family,expect_non_abelian",
    [
        ("dihedral", True),
        ("dihedral_abelian_prism", False),
    ],
)
def test_ensure_transition_cover_contract_and_commutator(
    group_family: str, expect_non_abelian: bool
) -> None:
    from ghost.core import build_action_typed_transition_sheaf
    from ghost.core.types import assert_disjoint_anchor_sets
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    params = FiniteGroupParams(
        group_family=group_family,
        order_n=80,
        seq_len=44,
        world_seed=42,
        pool_size=1200,
        ensure_transition_cover=True,
    )
    world = FiniteGroupWorld(params)
    cover_ids = world._pool.transition_cover_ids
    assert cover_ids.dtype == np.int64
    assert cover_ids.ndim == 1
    assert not cover_ids.flags.writeable
    assert bool(np.all(cover_ids[:-1] < cover_ids[1:]))
    assert world.min_transition_cover_size == int(cover_ids.shape[0])
    assert world.min_transition_cover_size <= 700

    splits = world.sample_disjoint_splits(
        {"ghost_pool": 700, "train": 100, "probe_train": 100, "eval": 200},
        seed=42,
    )
    assert_disjoint_anchor_sets(splits)
    assert world.compute_string_overlap_rate(splits) == 0.0

    trans = world.render_transitions(splits["ghost_pool"])
    uniq = trans["unique_transitions"]
    total_edges = world.n_total_states * world.n_generators
    assert float(uniq.shape[0] / total_edges) == 1.0

    d = world.n_total_states
    sheaf = build_action_typed_transition_sheaf(
        world.world_id,
        np.arange(d, dtype=np.int64),
        uniq,
        trans["action_labels"],
        stalk_dim=d,
        transport_kind="householder",
        n_householder=d,
        seed=42,
    )
    comm = sheaf.commutator_norm()
    if expect_non_abelian:
        assert comm > 1.0
    else:
        assert comm < 1e-6


def test_ensure_transition_cover_error_validation() -> None:
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    with pytest.raises(ValueError, match="ensure_transition_cover must be a bool"):
        FiniteGroupParams(ensure_transition_cover="yes")  # type: ignore[arg-type]

    # D_80 std has diameter=41 -> requires seq_len >= 42.
    with pytest.raises(ValueError, match="seq_len >= diameter \\+ 1"):
        FiniteGroupWorld(
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                seq_len=41,
                pool_size=600,
                ensure_transition_cover=True,
            )
        )

    # pool_size too small to cover all 480 edges of D_80 std.
    with pytest.raises(ValueError, match="exhausted while ensuring full transition cover"):
        FiniteGroupWorld(
            FiniteGroupParams(
                group_family="dihedral",
                order_n=80,
                seq_len=44,
                pool_size=180,
                ensure_transition_cover=True,
            )
        )

    # ghost_pool smaller than min_transition_cover_size.
    world = FiniteGroupWorld(
        FiniteGroupParams(
            group_family="dihedral",
            order_n=80,
            seq_len=44,
            pool_size=1200,
            ensure_transition_cover=True,
        )
    )
    with pytest.raises(ValueError, match="min_transition_cover_size"):
        world.sample_disjoint_splits(
            {"ghost_pool": world.min_transition_cover_size - 1, "eval": 100},
            seed=42,
        )


def test_group_bodies_dropout_ofat_validation_and_pair_cnn_upgrade(tmp_path: Path) -> None:
    from ghost.bodies import GroupGRUBody, GroupPairCNNBody, GroupTransformerBody
    from ghost.core.types import ObservationView
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    world = FiniteGroupWorld(
        FiniteGroupParams(group_family="symmetric_s4", seq_len=12, pool_size=160, world_seed=7)
    )
    anchors = world.sample_anchors(32, seed=13)
    views = world.render_views(anchors)
    targets = world.render_targets(anchors)["group_element"]
    n_classes = world.n_total_states

    # Backward-compatible GroupPairCNNBody call signature (no new kwargs required).
    cnn_compat = GroupPairCNNBody(
        body_id="cnn_compat",
        in_channels=world.params.vocab_size + 3,
        seq_len=12,
        channels=48,
        readout_channels=16,
        latent_dim=64,
        n_classes=n_classes,
        init_seed=5,
    )
    assert cnn_compat.available_layers == ("conv_1", "conv_2", "conv_3", "latent")
    assert cnn_compat.spec().hyperparams["dilations"] == [1, 2, 4]
    assert cnn_compat.spec().hyperparams["readout_hidden_dim"] == 128
    assert cnn_compat.spec().hyperparams["dropout"] == 0.10

    # Invalid dropout values rejected on all 3 bodies.
    for cls_fn in (
        lambda d: GroupTransformerBody(seq_len=12, n_classes=n_classes, dropout=d),
        lambda d: GroupGRUBody(seq_len=12, n_classes=n_classes, dropout=d),
        lambda d: GroupPairCNNBody(seq_len=12, n_classes=n_classes, dropout=d),
    ):
        for bad in (-0.1, 1.0, 1.5, float("nan"), True):
            with pytest.raises(ValueError, match="dropout"):
                cls_fn(bad)  # type: ignore[arg-type]

    # OFAT: dropout=0.0 vs dropout=0.3 identical at eval init, measurably different after train.
    configs = [
        ("tf", "tokens", lambda d: GroupTransformerBody(body_id=f"tf_{d}", seq_len=12, n_classes=n_classes, dropout=d, init_seed=21)),
        ("gru", "onehot_seq", lambda d: GroupGRUBody(body_id=f"gru_{d}", seq_len=12, n_classes=n_classes, dropout=d, init_seed=22)),
        ("cnn", "pair_grid", lambda d: GroupPairCNNBody(body_id=f"cnn_{d}", seq_len=12, n_classes=n_classes, dropout=d, init_seed=23)),
    ]
    for tag, vname, factory in configs:
        b0 = factory(0.0)
        b3 = factory(0.3)
        assert b0.spec().hyperparams["dropout"] == 0.0
        assert b3.spec().hyperparams["dropout"] == 0.3

        # Eval mode invariance before training.
        z0_init = b0.extract_embeddings(views[vname], ("latent",))["latent"].embeddings
        z3_init = b3.extract_embeddings(views[vname], ("latent",))["latent"].embeddings
        assert np.array_equal(z0_init, z3_init)

        # Training diverges measurably with dropout > 0.
        r0 = b0.fit(views[vname], targets, seed=99, epochs=3, batch_size=16)
        r3 = b3.fit(views[vname], targets, seed=99, epochs=3, batch_size=16)
        assert abs(r0["final_train_epoch_loss"] - r3["final_train_epoch_loss"]) > 1e-6

        # Exact safetensors roundtrip with non-zero dropout.
        w_path = tmp_path / f"{tag}_drop03.safetensors"
        z_before = b3.extract_embeddings(views[vname], ("latent",))["latent"].embeddings
        b3.export_weights(w_path)
        b3.load_weights(w_path)
        z_after = b3.extract_embeddings(views[vname], ("latent",))["latent"].embeddings
        assert float(np.max(np.abs(z_before - z_after))) == 0.0

        # Extreme input stability check.
        if vname != "tokens":
            ext_data = np.full_like(views[vname].data, -1e3, dtype=np.float32)
            ext_view = ObservationView(
                view_name=vname,
                modality=views[vname].modality,
                anchor_ids=anchors.anchor_ids,
                data=ext_data,
            )
            ext_embs = b3.extract_embeddings(ext_view, ("latent",))["latent"].embeddings
            assert np.all(np.isfinite(ext_embs))
        else:
            ext_tok = np.full_like(views[vname].data, world.params.vocab_size - 1, dtype=np.int64)
            ext_view = ObservationView(
                view_name=vname,
                modality=views[vname].modality,
                anchor_ids=anchors.anchor_ids,
                data=ext_tok,
            )
            ext_embs = b3.extract_embeddings(ext_view, ("latent",))["latent"].embeddings
            assert np.all(np.isfinite(ext_embs))


def test_group_transformer_num_layers_contract_and_ofat(tmp_path: Path) -> None:
    from ghost.bodies import GroupTransformerBody
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld

    world = FiniteGroupWorld(
        FiniteGroupParams(group_family="symmetric_s4", seq_len=12, pool_size=160, world_seed=11)
    )
    anchors = world.sample_anchors(32, seed=19)
    views = world.render_views(anchors)
    targets = world.render_targets(anchors)["group_element"]
    n_classes = world.n_total_states

    # Invalid num_layers rejected explicitly.
    for bad_layers in (0, -1, True):
        with pytest.raises(ValueError, match="num_layers"):
            GroupTransformerBody(
                seq_len=12,
                num_layers=bad_layers,  # type: ignore[arg-type]
                n_classes=n_classes,
            )

    # 4-layer contract with d_model=80, nhead=4, dim_feedforward=240.
    tf4 = GroupTransformerBody(
        body_id="gtf_l4",
        seq_len=12,
        num_layers=4,
        d_model=80,
        nhead=4,
        dim_feedforward=240,
        latent_dim=64,
        n_classes=n_classes,
        dropout=0.05,
        init_seed=31,
    )
    exp_layers = ("block_1", "block_2", "block_3", "block_4", "latent")
    assert tf4.available_layers == exp_layers
    spec4 = tf4.spec()
    assert spec4.hyperparams["num_layers"] == 4
    assert spec4.hyperparams["d_model"] == 80
    assert spec4.hyperparams["dim_feedforward"] == 240
    assert spec4.layer_dims == {
        "block_1": 80,
        "block_2": 80,
        "block_3": 80,
        "block_4": 80,
        "latent": 64,
    }

    rep4 = tf4.fit(views["tokens"], targets, seed=41, epochs=3, batch_size=16)
    assert np.isfinite(rep4["final_train_epoch_loss"])

    preds = tf4.predict(views["tokens"])
    assert preds.shape == (32,)
    assert preds.dtype == np.int64
    assert int(preds.min()) >= 0 and int(preds.max()) < n_classes

    embs1 = tf4.extract_embeddings(views["tokens"], exp_layers)
    assert set(embs1.keys()) == set(exp_layers)
    for lname in exp_layers:
        assert embs1[lname].embeddings.shape == (32, spec4.layer_dims[lname])
        assert np.all(np.isfinite(embs1[lname].embeddings))

    with pytest.raises(ValueError):
        tf4.extract_embeddings(views["tokens"], ("block_5",))

    # Exact safetensors roundtrip (0.0 diff).
    w_path = tmp_path / "gtf_l4.safetensors"
    tf4.export_weights(w_path)
    tf4.load_weights(w_path)
    embs2 = tf4.extract_embeddings(views["tokens"], exp_layers)
    for lname in exp_layers:
        assert float(np.max(np.abs(embs1[lname].embeddings - embs2[lname].embeddings))) == 0.0

    # OFAT: num_layers=3 vs num_layers=4 changes parameter count and trained loss.
    tf3 = GroupTransformerBody(
        body_id="gtf_l3",
        seq_len=12,
        num_layers=3,
        d_model=80,
        nhead=4,
        dim_feedforward=240,
        latent_dim=64,
        n_classes=n_classes,
        dropout=0.05,
        init_seed=31,
    )
    assert tf3.available_layers == ("block_1", "block_2", "block_3", "latent")
    assert tf4.spec().hyperparams["parameter_count"] > tf3.spec().hyperparams["parameter_count"]
    rep3 = tf3.fit(views["tokens"], targets, seed=41, epochs=3, batch_size=16)
    assert abs(rep4["final_train_epoch_loss"] - rep3["final_train_epoch_loss"]) > 1e-6


def test_dispersed_thinning_geometric_contract() -> None:
    from collections import deque

    from ghost.core.types import GhostGraph
    from ghost.genesis.conditioning import (
        extract_ghost_geodesic_vector,
        ghost_geodesic_feature_names,
    )
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld
    from ghost.worlds.group.algebra import GHOST_STATE_SAMPLING_VERSION

    assert GHOST_STATE_SAMPLING_VERSION == "dispersed_thinning_v2"
    geo_names = ghost_geodesic_feature_names()
    rad_diam_idx = geo_names.index("geo_rad_diam_ratio")

    # |G| > 160 regimes: dispersed thinning must eliminate contiguous holes and preserve S^1 topology.
    over_160_cases = [
        FiniteGroupParams(
            group_family="dihedral",
            order_n=91,
            extra_rot_step=3,
            seq_len=18,
            pool_size=400,
            world_seed=42,
        ),
        FiniteGroupParams(
            group_family="dihedral",
            order_n=95,
            extra_rot_step=4,
            seq_len=16,
            pool_size=400,
            world_seed=42,
        ),
        FiniteGroupParams(
            group_family="symmetric_s4_cyclic",
            cyclic_order=7,
            seq_len=12,
            pool_size=400,
            world_seed=42,
        ),
    ]

    for params in over_160_cases:
        w1 = FiniteGroupWorld(params)
        w2 = FiniteGroupWorld(params)

        # Determinism with identical seed.
        assert np.array_equal(w1._pool.ghost_reserve_ids, w2._pool.ghost_reserve_ids)
        assert np.array_equal(w1._pool.state_indices, w2._pool.state_indices)
        assert np.array_equal(w1._pool.tokens, w2._pool.tokens)

        selected_states = w1._pool.state_indices[w1._pool.ghost_reserve_ids].tolist()
        assert len(selected_states) == 160
        selected_set = set(selected_states)
        assert len(selected_set) == 160
        assert 0 in selected_set

        dropped = [s for s in range(w1.n_total_states) if s not in selected_set]
        assert len(dropped) == w1.n_total_states - 160
        assert len(dropped) > 0

        # Pairwise minimum Cayley distance among dropped states >= 2 (zero adjacent drops).
        sub_dist = w1._pool.dist_matrix[np.ix_(dropped, dropped)]
        iu = np.triu_indices(len(dropped), k=1)
        min_drop_sep = int(np.min(sub_dist[iu]))
        assert min_drop_sep >= 2, (
            f"Adjacent dropped states found for {params.group_family} "
            f"(n={params.order_n}): min_drop_sep={min_drop_sep}"
        )

        # Induced undirected Cayley subgraph of selected 160 states must be a single connected component.
        n_states, n_gens = w1.mul_table.shape
        adj: list[set[int]] = [set() for _ in range(n_states)]
        for u in range(n_states):
            for a in range(n_gens):
                v = int(w1.mul_table[u, a])
                if v != u:
                    adj[u].add(v)
                    adj[v].add(u)
        visited: set[int] = {selected_states[0]}
        q: deque[int] = deque([selected_states[0]])
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt in selected_set and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        assert len(visited) == len(selected_set), (
            f"Induced Cayley subgraph disconnected: {len(visited)}/{len(selected_set)}"
        )

        # GT k=10 graph must preserve S^1 / manifold topology (geo_rad_diam_ratio >= 0.80).
        splits = w1.sample_disjoint_splits({"ghost": 160, "eval": 40}, seed=42)
        gt_chart = w1.ground_truth_chart(splits["ghost"], k=10)
        edges = [
            (i, int(gt_chart.neighbors[i, j]))
            for i in range(gt_chart.n_anchors)
            for j in range(gt_chart.k)
        ]
        weights = [
            float(gt_chart.weights[i, j])
            for i in range(gt_chart.n_anchors)
            for j in range(gt_chart.k)
        ]
        gg = GhostGraph(
            world_id=w1.world_id,
            anchor_ids=splits["ghost"].anchor_ids,
            source_ids=(w1.world_id,),
            adjacency_indices=np.asarray(edges, dtype=np.int64),
            edge_weights=np.asarray(weights, dtype=np.float64),
            null_baseline_mean=0.0,
            null_baseline_std=0.0,
            calibrated_alignment_score=0.0,
        )
        geo_vec = extract_ghost_geodesic_vector(gg)
        rad_diam = float(geo_vec[rad_diam_idx])
        assert rad_diam >= 0.80, (
            f"Topology severed for {w1.world_id}: geo_rad_diam_ratio={rad_diam:.4f} < 0.80"
        )

    # |G| <= 160 (d80_j3): all 160 states selected with zero drops.
    w_exact = FiniteGroupWorld(
        FiniteGroupParams(
            group_family="dihedral",
            order_n=80,
            extra_rot_step=3,
            seq_len=16,
            pool_size=400,
            world_seed=42,
        )
    )
    sel_exact = set(w_exact._pool.state_indices[w_exact._pool.ghost_reserve_ids].tolist())
    assert len(sel_exact) == 160
    assert sel_exact == set(range(160))
