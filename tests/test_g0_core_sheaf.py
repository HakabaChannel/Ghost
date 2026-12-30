"""Unit, contract, invariant, and mathematical verification tests for ghost.core.sheaf (Phase G-0)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import ghost.core as ghost_core
from ghost.core.sheaf import (
    ActionTypedGhostSheaf,
    build_action_typed_transition_sheaf,
    build_gauge_invariant_spectral_features,
    build_transition_state_basis,
    conjugate_sheaf_operators,
    factorize_orthogonal_householder,
    fit_action_sheaf_operators,
    fit_orthogonal_gauge,
    lift_ghost_graph_to_sheaf,
    make_rewired_null_sheaf,
    make_swapped_null_sheaf,
    reconstruct_householder_transforms,
)
from ghost.core.types import GhostGraph


# ---------------------------------------------------------------------------
# Helpers for building deterministic test worlds & graphs
# ---------------------------------------------------------------------------


def _make_cycle_ghost_graph(n: int = 12, world_id: str = "world_cycle") -> GhostGraph:
    anchor_ids = np.arange(n, dtype=np.int64)
    edges = []
    weights = []
    for i in range(n):
        j = (i + 1) % n
        edges.append([i, j])
        edges.append([j, i])
        w = 0.7 + 0.3 * ((i % 3) / 2.0)
        weights.append(w)
        weights.append(w)
    # Add two chords to break perfect regularity so degree/curvature vary
    edges.extend([[0, 3], [3, 0], [1, 5], [5, 1]])
    weights.extend([0.5, 0.5, 0.9, 0.9])
    return GhostGraph(
        world_id=world_id,
        anchor_ids=anchor_ids,
        source_ids=("body_a", "body_b"),
        adjacency_indices=np.array(edges, dtype=np.int64),
        edge_weights=np.array(weights, dtype=np.float64),
        null_baseline_mean=0.1,
        null_baseline_std=0.02,
        calibrated_alignment_score=3.5,
    )


def _make_z_mod_transitions(n: int = 11, shifts: tuple[int, ...] = (1, 3)) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    anchor_ids = np.arange(n, dtype=np.int64)
    rows = []
    for a_idx, shift in enumerate(shifts):
        for s in range(n):
            rows.append([s, a_idx, (s + shift) % n])
    labels = tuple(f"add_{shift}" for shift in shifts)
    return anchor_ids, np.array(rows, dtype=np.int64), labels


def _make_dihedral_transitions(k: int = 6) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Non-commutative dihedral group D_k (2k elements): r^k = s^2 = 1, s r = r^{-1} s."""
    n = 2 * k
    anchor_ids = np.arange(n, dtype=np.int64)
    # Element encoding: 0..k-1 -> r^i, k..2k-1 -> s r^i
    rows = []
    for elem in range(n):
        is_ref = elem >= k
        rot = elem % k
        # Action 0: left-multiply by r
        # r * (r^i) = r^{i+1}, r * (s r^i) = s r^{i-1}
        next_r = (rot + 1) % k if not is_ref else k + ((rot - 1) % k)
        rows.append([elem, 0, next_r])
        # Action 1: left-multiply by s
        # s * (r^i) = s r^i, s * (s r^i) = r^i
        next_s = (k + rot) if not is_ref else rot
        rows.append([elem, 1, next_s])
    return anchor_ids, np.array(rows, dtype=np.int64), ("rot_r", "flip_s")


def _make_dyck2_stack_transitions(max_depth: int = 3) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Non-commutative Dyck-2 bounded stack automaton with 4 bracket actions."""
    states: list[tuple[int, ...]] = [()]
    idx = 0
    while idx < len(states):
        st = states[idx]
        idx += 1
        if len(st) < max_depth:
            states.append(st + (0,))
            states.append(st + (1,))
    state_to_id = {st: i for i, st in enumerate(states)}
    rows = []
    for st, sid in state_to_id.items():
        if len(st) < max_depth:
            rows.append([sid, 0, state_to_id[st + (0,)]])  # open_0
            rows.append([sid, 2, state_to_id[st + (1,)]])  # open_1
        if len(st) > 0:
            if st[-1] == 0:
                rows.append([sid, 1, state_to_id[st[:-1]]])  # close_0
            else:
                rows.append([sid, 3, state_to_id[st[:-1]]])  # close_1
    anchor_ids = np.arange(len(states), dtype=np.int64)
    return anchor_ids, np.array(rows, dtype=np.int64), ("open_0", "close_0", "open_1", "close_1")


def _make_valid_sheaf(transport_kind: str = "orthogonal", stalk_dim: int = 4) -> ActionTypedGhostSheaf:
    anchor_ids = np.arange(4, dtype=np.int64)
    edge_src = np.array([0, 1, 2, 3], dtype=np.int64)
    edge_dst = np.array([1, 2, 3, 0], dtype=np.int64)
    edge_action = np.array([0, 0, 1, 1], dtype=np.int64)
    edge_weights = np.array([1.0, 0.8, 1.2, 0.9], dtype=np.float64)
    q0 = np.eye(stalk_dim, dtype=np.float64)
    q1 = np.eye(stalk_dim, dtype=np.float64)
    q1[0, 0] = -1.0
    q = np.stack([q0, q1], axis=0)

    edge_angles = np.zeros((4, stalk_dim // 2), dtype=np.float64) if transport_kind == "gauge_rope" else None
    hv = None
    if transport_kind == "householder":
        hv = np.zeros((2, 1, stalk_dim), dtype=np.float64)
        hv[1, 0, 0] = 1.0  # reflects axis 0 -> diag(-1, 1, 1, ...)
    node_tau = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    return ActionTypedGhostSheaf(
        world_id="world_test",
        anchor_ids=anchor_ids,
        action_labels=("act_a", "act_b"),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_action=edge_action,
        edge_weights=edge_weights,
        stalk_dim=stalk_dim,
        transport_kind=transport_kind,
        action_transforms=q,
        edge_angles=edge_angles,
        householder_vectors=hv,
        node_tau=node_tau,
        metadata={"tag": "unit"},
    )


# ---------------------------------------------------------------------------
# 1. INV-1 AST Isolation & Zero Bare Assert Tests
# ---------------------------------------------------------------------------


def test_sheaf_ast_inv1_isolation_and_zero_bare_assert() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sheaf_path = repo_root / "src" / "ghost" / "core" / "sheaf.py"
    source = sheaf_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(sheaf_path))

    # Zero bare assert statements
    assert_lines = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)
    ]
    assert assert_lines == [], f"Found bare assert in sheaf.py at lines {assert_lines}"

    # Strict allowlist: stdlib + numpy + ghost.core (ZERO torch/scipy/sklearn/pickle/downstream)
    forbidden_prefixes = (
        "torch",
        "scipy",
        "sklearn",
        "pickle",
        "tensorflow",
        "jax",
        "flax",
        "pandas",
        "matplotlib",
        "ghost.worlds",
        "ghost.bodies",
        "ghost.genesis",
        "ghost.eval",
        "ghost.viz",
        "ghost.runtime",
        "ghost.substrate",
    )
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(p + ".") for p in forbidden_prefixes):
                    violations.append(f"import {name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1:
                violations.append(f"relative import level {node.level}")
            elif node.module:
                mod = node.module
                if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                    violations.append(f"from {mod} import ...")
    assert violations == [], f"INV-1 violations in sheaf.py: {violations}"


def test_core_init_reexports_sheaf_symbols() -> None:
    expected = (
        "ActionTypedGhostSheaf",
        "build_gauge_invariant_spectral_features",
        "lift_ghost_graph_to_sheaf",
        "build_action_typed_transition_sheaf",
        "conjugate_sheaf_operators",
        "fit_action_sheaf_operators",
        "fit_orthogonal_gauge",
        "make_rewired_null_sheaf",
        "make_swapped_null_sheaf",
    )
    for name in expected:
        assert hasattr(ghost_core, name), f"ghost.core missing export {name}"
        assert name in ghost_core.__all__
    assert ghost_core.__all__ == sorted(ghost_core.__all__)


# ---------------------------------------------------------------------------
# 2. ActionTypedGhostSheaf Contract & Immutability Tests (INV-2..6)
# ---------------------------------------------------------------------------


def test_action_typed_ghost_sheaf_valid_and_immutable() -> None:
    raw_ids = np.array([0, 2, 5, 9], dtype=np.int64)
    raw_src = np.array([0, 1, 2, 3], dtype=np.int64)
    raw_dst = np.array([1, 2, 3, 0], dtype=np.int64)
    raw_act = np.array([0, 0, 1, 1], dtype=np.int64)
    raw_w = np.array([1.0, 2.0, 1.5, 0.5], dtype=np.float64)
    raw_q = np.stack([np.eye(4), np.eye(4)], axis=0)
    raw_ang = np.zeros((4, 2), dtype=np.float64)
    raw_tau = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    meta = {"seed": 42, "nested": [1, 2, 3]}

    sheaf = ActionTypedGhostSheaf(
        world_id="w_immut",
        anchor_ids=raw_ids,
        action_labels=("a0", "a1"),
        edge_src=raw_src,
        edge_dst=raw_dst,
        edge_action=raw_act,
        edge_weights=raw_w,
        stalk_dim=4,
        transport_kind="gauge_rope",
        action_transforms=raw_q,
        edge_angles=raw_ang,
        node_tau=raw_tau,
        metadata=meta,
    )

    assert sheaf.n_nodes == 4
    assert sheaf.n_edges == 4
    assert sheaf.n_actions == 2
    assert sheaf.commutator_norm() == 0.0
    assert isinstance(sheaf.metadata, MappingProxyType)

    # Mutating caller inputs must not affect frozen sheaf
    raw_ids[0] = 999
    raw_src[0] = 3
    raw_w[0] = -10.0
    raw_q[0, 0, 0] = 99.0
    raw_ang[0, 0] = 5.0
    raw_tau[0] = -1.0
    meta["seed"] = -1
    assert sheaf.anchor_ids[0] == 0
    assert sheaf.edge_src[0] == 0
    assert sheaf.edge_weights[0] == 1.0
    assert sheaf.action_transforms[0, 0, 0] == 1.0
    assert sheaf.edge_angles is not None and sheaf.edge_angles[0, 0] == 0.0
    assert sheaf.node_tau is not None and sheaf.node_tau[0] == 0.5
    assert sheaf.metadata["seed"] == 42

    # Direct writes must fail
    with pytest.raises(AttributeError):
        sheaf.world_id = "mutated"  # type: ignore[misc]
    for arr in (
        sheaf.anchor_ids,
        sheaf.edge_src,
        sheaf.edge_dst,
        sheaf.edge_action,
        sheaf.edge_weights,
        sheaf.action_transforms,
        sheaf.edge_angles,
        sheaf.node_tau,
    ):
        assert arr is not None
        with pytest.raises(ValueError):
            arr.flat[0] = 0


def test_action_typed_ghost_sheaf_rejects_invalid_inputs() -> None:
    base = _make_valid_sheaf("orthogonal", stalk_dim=4)

    # Duplicate anchor_ids
    with pytest.raises(ValueError, match="unique"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=np.array([0, 1, 1, 2], dtype=np.int64),
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="orthogonal",
            action_transforms=base.action_transforms,
        )

    # Unsorted anchor_ids
    with pytest.raises(ValueError, match="sorted"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=np.array([0, 3, 2, 4], dtype=np.int64),
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="orthogonal",
            action_transforms=base.action_transforms,
        )

    # Non-orthogonal action_transforms
    bad_q = base.action_transforms.copy()
    bad_q[0] = 2.0 * np.eye(4)
    with pytest.raises(ValueError, match="orthogonal"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="orthogonal",
            action_transforms=bad_q,
        )

    # NaN / Inf in edge_weights
    for bad_val in (np.nan, np.inf, 0.0, -1.0):
        bad_w = base.edge_weights.copy()
        bad_w[0] = bad_val
        with pytest.raises(ValueError):
            ActionTypedGhostSheaf(
                world_id=base.world_id,
                anchor_ids=base.anchor_ids,
                action_labels=base.action_labels,
                edge_src=base.edge_src,
                edge_dst=base.edge_dst,
                edge_action=base.edge_action,
                edge_weights=bad_w,
                stalk_dim=4,
                transport_kind="orthogonal",
                action_transforms=base.action_transforms,
            )

    # Odd stalk_dim with gauge_rope
    with pytest.raises(ValueError, match="even"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=3,
            transport_kind="gauge_rope",
            action_transforms=np.stack([np.eye(3), np.eye(3)], axis=0),
            edge_angles=np.zeros((4, 1), dtype=np.float64),
        )

    # Missing edge_angles when gauge_rope
    with pytest.raises(ValueError, match="edge_angles"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="gauge_rope",
            action_transforms=base.action_transforms,
            edge_angles=None,
        )

    # Mismatched householder_vectors vs action_transforms
    bad_hv = np.zeros((2, 1, 4), dtype=np.float64)
    bad_hv[0, 0, 0] = 1.0  # reflects axis 0, but base.action_transforms[0] is I
    with pytest.raises(ValueError, match="reconstruction"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="householder",
            action_transforms=base.action_transforms,
            householder_vectors=bad_hv,
        )

    # Non-positive node_tau
    with pytest.raises(ValueError, match="strictly positive"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="orthogonal",
            action_transforms=base.action_transforms,
            node_tau=np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64),
        )

    # Non-JSON-serializable metadata (NaN)
    with pytest.raises(ValueError, match="JSON"):
        ActionTypedGhostSheaf(
            world_id=base.world_id,
            anchor_ids=base.anchor_ids,
            action_labels=base.action_labels,
            edge_src=base.edge_src,
            edge_dst=base.edge_dst,
            edge_action=base.edge_action,
            edge_weights=base.edge_weights,
            stalk_dim=4,
            transport_kind="orthogonal",
            action_transforms=base.action_transforms,
            metadata={"bad": float("nan")},
        )


# ---------------------------------------------------------------------------
# 3. Gauge-Invariant Spectral Features & lift_ghost_graph_to_sheaf Tests
# ---------------------------------------------------------------------------


def test_spectral_features_are_permutation_equivariant_and_finite() -> None:
    ghost = _make_cycle_ghost_graph(n=12)
    src = ghost.adjacency_indices[:, 0]
    dst = ghost.adjacency_indices[:, 1]
    w = ghost.edge_weights

    nf1, ef1 = build_gauge_invariant_spectral_features(src, dst, w, ghost.n_anchors)
    assert nf1.shape == (12, 6)
    assert ef1.shape == (ghost.n_edges, 10)
    assert np.all(np.isfinite(nf1))
    assert np.all(np.isfinite(ef1))

    # Relabel nodes by an arbitrary permutation: node/edge features must match exactly
    rng = np.random.default_rng(7)
    perm = rng.permutation(12)
    inv_perm = np.argsort(perm)
    src_p = perm[src]
    dst_p = perm[dst]
    nf2, ef2 = build_gauge_invariant_spectral_features(src_p, dst_p, w, ghost.n_anchors)

    np.testing.assert_allclose(nf2[perm], nf1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ef2, ef1, atol=1e-10, rtol=1e-10)
    # Verify inv_perm aligns back identically
    np.testing.assert_allclose(nf2, nf1[inv_perm], atol=1e-10, rtol=1e-10)


def test_lift_ghost_graph_to_sheaf_determinism_invariance_and_tau() -> None:
    ghost = _make_cycle_ghost_graph(n=14)
    sheaf1 = lift_ghost_graph_to_sheaf(ghost, stalk_dim=16, transport_kind="gauge_rope")
    sheaf2 = lift_ghost_graph_to_sheaf(ghost, stalk_dim=16, transport_kind="gauge_rope")

    assert sheaf1.action_labels == ("geodesic",)
    assert sheaf1.n_nodes == 14
    assert sheaf1.n_edges == ghost.n_edges
    assert sheaf1.edge_angles is not None
    assert sheaf1.edge_angles.shape == (ghost.n_edges, 8)
    assert sheaf1.node_tau is not None
    assert sheaf1.node_tau.shape == (14,)
    assert np.all(sheaf1.node_tau >= 0.25) and np.all(sheaf1.node_tau <= 4.0)
    assert sheaf1.commutator_norm() == 0.0

    # Strict determinism
    np.testing.assert_array_equal(sheaf1.edge_angles, sheaf2.edge_angles)
    np.testing.assert_array_equal(sheaf1.node_tau, sheaf2.node_tau)

    # Antisymmetry of Gauge-RoPE angles for opposite directed edges (u,v) vs (v,u)
    edge_lookup = {
        (int(u), int(v)): idx
        for idx, (u, v) in enumerate(zip(sheaf1.edge_src, sheaf1.edge_dst))
    }
    for (u, v), idx_uv in edge_lookup.items():
        if (v, u) in edge_lookup:
            idx_vu = edge_lookup[(v, u)]
            np.testing.assert_allclose(
                sheaf1.edge_angles[idx_uv], -sheaf1.edge_angles[idx_vu], atol=1e-12
            )

    # With anchor_embeddings: deterministic and antisymmetric
    rng = np.random.default_rng(123)
    angles_circle = np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False)
    emb = np.column_stack(
        [np.cos(angles_circle), np.sin(angles_circle), np.cos(2 * angles_circle), np.sin(2 * angles_circle)]
    ) + 0.01 * rng.standard_normal((14, 4))
    sheaf_emb1 = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=emb
    )
    sheaf_emb2 = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=emb
    )
    assert sheaf_emb1.edge_angles is not None and sheaf_emb2.edge_angles is not None
    np.testing.assert_array_equal(sheaf_emb1.edge_angles, sheaf_emb2.edge_angles)
    # Non-trivial geometric angles extracted from embeddings
    assert float(np.max(np.abs(sheaf_emb1.edge_angles))) > 0.1
    for (u, v), idx_uv in edge_lookup.items():
        if (v, u) in edge_lookup:
            idx_vu = edge_lookup[(v, u)]
            np.testing.assert_allclose(
                sheaf_emb1.edge_angles[idx_uv], -sheaf_emb1.edge_angles[idx_vu], atol=1e-12
            )


# ---------------------------------------------------------------------------
# 4. Action-Typed Transition Sheaf Tests (Abelian Z_11 + Non-Commutative Worlds)
# ---------------------------------------------------------------------------


def test_householder_factorization_exact_when_k_equals_d() -> None:
    rng = np.random.default_rng(99)
    for d in (4, 8, 16):
        q_rand, _ = np.linalg.qr(rng.standard_normal((d, d)))
        vecs, q_recon = factorize_orthogonal_householder(q_rand, n_householder=d)
        assert vecs.shape == (d, d)
        np.testing.assert_allclose(q_recon, q_rand, atol=1e-12)
        np.testing.assert_allclose(q_recon.T @ q_recon, np.eye(d), atol=1e-12)
        # Verify vector-application convention matches matrix product
        x = rng.standard_normal(d)
        y_seq = x.copy()
        for k in range(d):
            v = vecs[k]
            if np.linalg.norm(v) > 1e-12:
                y_seq = y_seq - 2.0 * float(np.dot(v, y_seq)) * v
        np.testing.assert_allclose(y_seq, q_recon @ x, atol=1e-12)


def test_transition_sheaf_abelian_z11_and_z59() -> None:
    # Z_11 with stalk_dim=16, full Householder
    ids11, trans11, labels11 = _make_z_mod_transitions(n=11, shifts=(1, 3))
    sheaf11 = build_action_typed_transition_sheaf(
        world_id="z11",
        anchor_ids=ids11,
        transitions=trans11,
        action_labels=labels11,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        seed=0,
    )
    assert sheaf11.n_nodes == 11
    assert sheaf11.n_actions == 2
    assert sheaf11.householder_vectors is not None
    assert sheaf11.node_tau is not None and np.all(sheaf11.node_tau > 0)

    # Orthogonality & Householder reconstruction accuracy
    for a in range(sheaf11.n_actions):
        qa = sheaf11.action_transforms[a]
        np.testing.assert_allclose(qa.T @ qa, np.eye(16), atol=1e-10)
    recon11 = reconstruct_householder_transforms(sheaf11.householder_vectors)
    assert float(np.max(np.abs(recon11 - sheaf11.action_transforms))) < 1e-12

    # Abelian Z_11 must have near-zero commutator norm!
    assert sheaf11.commutator_norm() < 1e-8

    # Exact rollout on Z_11
    psi11 = build_transition_state_basis(
        sheaf11.edge_src, sheaf11.edge_dst, sheaf11.edge_action, 11, 2, 16, seed=0
    )
    for u in range(11):
        pred = sheaf11.action_transforms[0] @ psi11[u]
        assert int(np.argmax(psi11 @ pred)) == (u + 1) % 11
        pred3 = sheaf11.action_transforms[1] @ psi11[u]
        assert int(np.argmax(psi11 @ pred3)) == (u + 3) % 11

    # Z_59 (N > stalk_dim=32) with ALL 59 shift actions: must stay abelian & exact!
    ids59, trans59, labels59 = _make_z_mod_transitions(n=59, shifts=tuple(range(59)))
    sheaf59 = build_action_typed_transition_sheaf(
        world_id="z59_full",
        anchor_ids=ids59,
        transitions=trans59,
        action_labels=labels59,
        stalk_dim=32,
        transport_kind="householder",
        n_householder=32,
        seed=0,
    )
    assert sheaf59.householder_vectors is not None
    recon59 = reconstruct_householder_transforms(sheaf59.householder_vectors)
    assert float(np.max(np.abs(recon59 - sheaf59.action_transforms))) < 1e-10
    assert sheaf59.commutator_norm() < 1e-9
    psi59 = build_transition_state_basis(
        sheaf59.edge_src, sheaf59.edge_dst, sheaf59.edge_action, 59, 59, 32, seed=0
    )
    # Check exact single-step rollout across a deterministic slice of (s, a) pairs
    for s in range(0, 59, 5):
        for a in (1, 7, 19, 41, 58):
            pred = sheaf59.action_transforms[a] @ psi59[s]
            assert int(np.argmax(psi59 @ pred)) == (s + a) % 59


def test_transition_sheaf_noncommutative_dihedral_and_dyck2() -> None:
    # 1. Dihedral group D_6 (N=12, stalk_dim=16)
    ids_d, trans_d, labels_d = _make_dihedral_transitions(k=6)
    sheaf_d = build_action_typed_transition_sheaf(
        world_id="dihedral_d6",
        anchor_ids=ids_d,
        transitions=trans_d,
        action_labels=labels_d,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=8,
        seed=0,
    )
    assert sheaf_d.householder_vectors is not None
    for a in range(sheaf_d.n_actions):
        qa = sheaf_d.action_transforms[a]
        np.testing.assert_allclose(qa.T @ qa, np.eye(16), atol=1e-10)
    recon_d = reconstruct_householder_transforms(sheaf_d.householder_vectors)
    assert float(np.max(np.abs(recon_d - sheaf_d.action_transforms))) < 1e-5
    assert sheaf_d.commutator_norm() > 0.1

    # 2. Dyck-2 stack automaton (depth=3 -> N=15, stalk_dim=16, non-commutative!)
    ids_s, trans_s, labels_s = _make_dyck2_stack_transitions(max_depth=3)
    sheaf_s = build_action_typed_transition_sheaf(
        world_id="dyck2_stack",
        anchor_ids=ids_s,
        transitions=trans_s,
        action_labels=labels_s,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        seed=0,
    )
    assert sheaf_s.householder_vectors is not None
    for a in range(sheaf_s.n_actions):
        qa = sheaf_s.action_transforms[a]
        np.testing.assert_allclose(qa.T @ qa, np.eye(16), atol=1e-10)
    recon_s = reconstruct_householder_transforms(sheaf_s.householder_vectors)
    assert float(np.max(np.abs(recon_s - sheaf_s.action_transforms))) < 1e-5
    assert sheaf_s.commutator_norm() > 0.1

    # Verify exact multi-step rollout accuracy on Dyck-2 sequences:
    # push 0, push 1, pop 1, pop 0 -> returns to empty stack (state 0)!
    psi_s = build_transition_state_basis(
        sheaf_s.edge_src,
        sheaf_s.edge_dst,
        sheaf_s.edge_action,
        sheaf_s.n_nodes,
        sheaf_s.n_actions,
        16,
        seed=0,
    )
    q = sheaf_s.action_transforms
    state = psi_s[0].copy()
    for act in (0, 2, 3, 1):  # open_0, open_1, close_1, close_0
        state = q[act] @ state
    assert int(np.argmax(psi_s @ state)) == 0
    # Non-commutative sequence order check: open_0 then open_1 != open_1 then open_0
    s_01 = q[2] @ (q[0] @ psi_s[0])
    s_10 = q[0] @ (q[2] @ psi_s[0])
    assert int(np.argmax(psi_s @ s_01)) != int(np.argmax(psi_s @ s_10))


# ---------------------------------------------------------------------------
# 5. Causal Null Controls: Rewired & Swapped Sheaf Tests
# ---------------------------------------------------------------------------


def test_make_rewired_null_sheaf_degree_preserving_and_erdos_renyi() -> None:
    # Test on gauge_rope sheaf lifted from GhostGraph
    ghost = _make_cycle_ghost_graph(n=14)
    sheaf_rope = lift_ghost_graph_to_sheaf(ghost, stalk_dim=8, transport_kind="gauge_rope")

    rew_deg = make_rewired_null_sheaf(sheaf_rope, mode="degree_preserving", seed=17)
    rew_deg_same = make_rewired_null_sheaf(sheaf_rope, mode="degree_preserving", seed=17)
    assert rew_deg.n_nodes == sheaf_rope.n_nodes
    assert rew_deg.n_edges == sheaf_rope.n_edges
    assert rew_deg.transport_kind == "gauge_rope"
    assert rew_deg.edge_angles is not None and sheaf_rope.edge_angles is not None
    # Deterministic for same seed
    np.testing.assert_array_equal(rew_deg.edge_src, rew_deg_same.edge_src)
    np.testing.assert_array_equal(rew_deg.edge_dst, rew_deg_same.edge_dst)
    np.testing.assert_array_equal(rew_deg.edge_angles, rew_deg_same.edge_angles)
    # Exact per-action out-degree and in-degree preserved
    orig_out = np.bincount(sheaf_rope.edge_src, minlength=sheaf_rope.n_nodes)
    orig_in = np.bincount(sheaf_rope.edge_dst, minlength=sheaf_rope.n_nodes)
    new_out = np.bincount(rew_deg.edge_src, minlength=sheaf_rope.n_nodes)
    new_in = np.bincount(rew_deg.edge_dst, minlength=sheaf_rope.n_nodes)
    np.testing.assert_array_equal(new_out, orig_out)
    np.testing.assert_array_equal(new_in, orig_in)
    # Edges actually changed
    orig_edges = set(zip(sheaf_rope.edge_src.tolist(), sheaf_rope.edge_dst.tolist()))
    new_edges = set(zip(rew_deg.edge_src.tolist(), rew_deg.edge_dst.tolist()))
    assert new_edges != orig_edges

    # Erdos-Renyi mode preserves total edge counts per action on multi-action householder sheaf
    ids_s, trans_s, labels_s = _make_dyck2_stack_transitions(max_depth=3)
    sheaf_hh = build_action_typed_transition_sheaf(
        world_id="dyck2",
        anchor_ids=ids_s,
        transitions=trans_s,
        action_labels=labels_s,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=8,
        seed=0,
    )
    rew_er = make_rewired_null_sheaf(sheaf_hh, mode="erdos_renyi", seed=23)
    assert rew_er.n_edges == sheaf_hh.n_edges
    assert rew_er.transport_kind == "householder"
    assert rew_er.householder_vectors is not None
    for a in range(sheaf_hh.n_actions):
        assert int(np.sum(rew_er.edge_action == a)) == int(np.sum(sheaf_hh.edge_action == a))
    # Scrambled transforms differ from original
    assert not np.allclose(rew_er.action_transforms, sheaf_hh.action_transforms)

    with pytest.raises(ValueError, match="mode"):
        make_rewired_null_sheaf(sheaf_rope, mode="invalid_mode")


def test_make_swapped_null_sheaf_cross_world_adaptation() -> None:
    # Target: gauge_rope continuous/graph world (N=14, A=1, d=8)
    target = lift_ghost_graph_to_sheaf(
        _make_cycle_ghost_graph(n=14, world_id="world_target"),
        stalk_dim=8,
        transport_kind="gauge_rope",
    )
    # Donor: multi-action householder discrete world (N=15, A=4, d=16)
    ids_s, trans_s, labels_s = _make_dyck2_stack_transitions(max_depth=3)
    donor = build_action_typed_transition_sheaf(
        world_id="world_donor",
        anchor_ids=ids_s,
        transitions=trans_s,
        action_labels=labels_s,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=8,
        seed=0,
    )

    swapped_1 = make_swapped_null_sheaf(target, donor, seed=31)
    swapped_2 = make_swapped_null_sheaf(target, donor, seed=31)
    assert swapped_1.world_id == target.world_id
    assert np.array_equal(swapped_1.anchor_ids, target.anchor_ids)
    assert swapped_1.action_labels == target.action_labels
    assert swapped_1.stalk_dim == target.stalk_dim
    assert swapped_1.transport_kind == target.transport_kind
    assert swapped_1.n_edges == target.n_edges
    assert swapped_1.metadata["donor_world_id"] == "world_donor"
    assert swapped_1.edge_angles is not None and swapped_2.edge_angles is not None
    np.testing.assert_array_equal(swapped_1.edge_src, swapped_2.edge_src)
    np.testing.assert_array_equal(swapped_1.edge_dst, swapped_2.edge_dst)
    np.testing.assert_array_equal(swapped_1.edge_angles, swapped_2.edge_angles)

    # Reverse direction: target is householder (N=15, A=4, d=16), donor is gauge_rope (N=14, A=1, d=8)
    swapped_rev = make_swapped_null_sheaf(donor, target, seed=41)
    assert swapped_rev.world_id == donor.world_id
    assert np.array_equal(swapped_rev.anchor_ids, donor.anchor_ids)
    assert swapped_rev.action_labels == donor.action_labels
    assert swapped_rev.stalk_dim == donor.stalk_dim
    assert swapped_rev.transport_kind == "householder"
    assert swapped_rev.householder_vectors is not None
    recon_rev = reconstruct_householder_transforms(swapped_rev.householder_vectors)
    assert float(np.max(np.abs(recon_rev - swapped_rev.action_transforms))) < 1e-10


def test_promoted_orthogonal_gauge_conjugation_and_action_sheaf_primitives() -> None:
    rng = np.random.default_rng(2026)
    k = 6
    n = 32
    q_r, r_tri = np.linalg.qr(rng.standard_normal((k, k)))
    r_true = q_r * np.where(np.diag(r_tri) < 0.0, -1.0, 1.0)[None, :]
    q_ops = []
    for _ in range(3):
        qa, ra = np.linalg.qr(rng.standard_normal((k, k)))
        q_ops.append(qa * np.where(np.diag(ra) < 0.0, -1.0, 1.0)[None, :])
    q_true = np.stack(q_ops, axis=0)

    z_a = rng.normal(size=(n, k))
    z_b = z_a @ r_true.T

    # Positive-scale invariance of fit_orthogonal_gauge across 1e-4 .. 1e4
    for s_a, s_b in ((1.0, 1.0), (1e-4, 1e4), (1e4, 1e-4)):
        r_fit = fit_orthogonal_gauge(z_a * s_a, z_b * s_b)
        np.testing.assert_allclose(r_fit.T @ r_fit, np.eye(k), atol=1e-12)
        np.testing.assert_allclose(r_fit, r_true, atol=1e-10)

    # Zero-variance degenerate inputs return identity without NaN
    np.testing.assert_array_equal(
        fit_orthogonal_gauge(np.ones((8, k)), np.ones((8, k))),
        np.eye(k, dtype=np.float64),
    )

    # Exact conjugation and 2-step homomorphism
    q_hat = conjugate_sheaf_operators(q_true, r_true)
    for a in range(3):
        np.testing.assert_allclose(q_hat[a].T @ q_hat[a], np.eye(k), atol=1e-12)
        for b in range(3):
            np.testing.assert_allclose(
                q_hat[b] @ q_hat[a], r_true @ (q_true[b] @ q_true[a]) @ r_true.T, atol=1e-11
            )

    with pytest.raises(ValueError, match="orthogonal"):
        conjugate_sheaf_operators(q_true, np.full((k, k), 2.0))

    # Action-centered fit_action_sheaf_operators removes arbitrary lexical offsets
    src = np.vstack([z_a + 15.0, z_a - 25.0, z_a + 40.0])
    dst = np.vstack(
        [
            ((z_a - np.mean(z_a, axis=0)) @ q_true[0].T) + 100.0,
            ((z_a - np.mean(z_a, axis=0)) @ q_true[1].T) - 70.0,
            ((z_a - np.mean(z_a, axis=0)) @ q_true[2].T) + 35.0,
        ]
    )
    acts = np.array([0] * n + [1] * n + [2] * n, dtype=np.int64)
    fit = fit_action_sheaf_operators(src, dst, acts, n_actions=3, action_center=True)
    assert fit["edge_coverage"] == 1.0
    assert fit["min_edges_per_action"] == n
    assert fit["action_centered"] is True
    for a in range(3):
        np.testing.assert_allclose(fit["operators"][a], q_true[a], atol=1e-10)
