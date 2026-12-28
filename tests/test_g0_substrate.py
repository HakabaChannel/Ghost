"""Unit, OFAT, numerical stability, serialization, and contract tests for Phase G-0 substrates."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ghost.core.sheaf import (
    ActionTypedGhostSheaf,
    build_action_typed_transition_sheaf,
    lift_ghost_graph_to_sheaf,
    make_rewired_null_sheaf,
)
from ghost.core.types import GhostGraph
from ghost.substrate import (
    ActionTransportConfig,
    ActionTypedSheafExecutor,
    GhostSubstrateTrunkConfig,
    GhostSubstrateTrunkModel,
    SheafHopfieldConfig,
    SheafHopfieldSubstrate,
    load_executor_safetensors,
    load_substrate_safetensors,
    save_executor_safetensors,
    save_substrate_safetensors,
)

_SUBSTRATE_DIR = Path(__file__).resolve().parents[1] / "src" / "ghost" / "substrate"


def _make_circle_ghost_graph(n_nodes: int = 36, k_ring: int = 2) -> tuple[GhostGraph, np.ndarray]:
    """Create a clean deterministic S^1 circle GhostGraph and its clean angles."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False, dtype=np.float64)
    src_list: list[int] = []
    dst_list: list[int] = []
    w_list: list[float] = []
    for i in range(n_nodes):
        for step in range(1, k_ring + 1):
            for delta in (-step, step):
                j = (i + delta) % n_nodes
                src_list.append(i)
                dst_list.append(j)
                w_list.append(1.0 / float(step))
    adj = np.stack([np.asarray(src_list, dtype=np.int64), np.asarray(dst_list, dtype=np.int64)], axis=1)
    weights = np.asarray(w_list, dtype=np.float64)
    ghost = GhostGraph(
        world_id="toy_s1_circle",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=adj,
        edge_weights=weights,
        null_baseline_mean=0.05,
        null_baseline_std=0.01,
        calibrated_alignment_score=5.0,
    )
    return ghost, angles


def _build_toy_stack_world(max_depth: int = 2) -> tuple[
    list[tuple[int, ...]],
    np.ndarray,
    tuple[str, ...],
    np.ndarray,
    dict[tuple[int, ...], int],
]:
    """Build a deterministic non-commutative 2-bracket stack automaton (Dyck-2 up to max_depth).

    Actions:
      0 = push_0 ('(')
      1 = pop_0  (')')
      2 = push_1 ('[')
      3 = pop_1  (']')
    """
    states: list[tuple[int, ...]] = [()]
    for b1 in (0, 1):
        states.append((b1,))
    if max_depth >= 2:
        for b1 in (0, 1):
            for b2 in (0, 1):
                states.append((b1, b2))
    if max_depth >= 3:
        for b1 in (0, 1):
            for b2 in (0, 1):
                for b3 in (0, 1):
                    states.append((b1, b2, b3))

    state_to_idx = {s: idx for idx, s in enumerate(states)}
    transitions: list[tuple[int, int, int]] = []
    for s, idx in state_to_idx.items():
        if len(s) < max_depth:
            transitions.append((idx, 0, state_to_idx[s + (0,)]))
            transitions.append((idx, 2, state_to_idx[s + (1,)]))
        if len(s) > 0:
            if s[-1] == 0:
                transitions.append((idx, 1, state_to_idx[s[:-1]]))
            else:
                transitions.append((idx, 3, state_to_idx[s[:-1]]))

    action_labels = ("push_0", "pop_0", "push_1", "pop_1")
    trans_arr = np.asarray(transitions, dtype=np.int64)
    anchor_ids = np.arange(len(states), dtype=np.int64)
    return states, trans_arr, action_labels, anchor_ids, state_to_idx


def _make_orthogonal_stack_features(
    states: list[tuple[int, ...]],
    stalk_dim: int = 16,
    seed: int = 7,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Generate exact non-commutative orthogonal state representations via free-group O(d) generators.

    For each state s = (b_1, ..., b_k), psi(s) = Q_{b_k} ... Q_{b_1} v_0, so:
    - push_0 applies Q_0, pop_0 applies Q_0^T (exact inverse!),
    - push_1 applies Q_1, pop_1 applies Q_1^T (exact inverse!),
    - Q_0 and Q_1 do NOT commute (||Q_0 Q_1 - Q_1 Q_0||_F > 0).
    """
    rng = np.random.default_rng(seed)
    gens: list[np.ndarray] = []
    for _ in range(2):
        g = rng.standard_normal((stalk_dim, stalk_dim)).astype(np.float64)
        q, r = np.linalg.qr(g)
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        gens.append(q * signs[None, :])
    q0, q1 = gens[0], gens[1]

    v0 = rng.standard_normal(stalk_dim).astype(np.float64)
    v0 /= np.linalg.norm(v0)

    feats = np.zeros((len(states), stalk_dim), dtype=np.float64)
    for idx, s in enumerate(states):
        v = v0.copy()
        for b in s:
            v = (q0 if b == 0 else q1) @ v
        feats[idx] = v
    return feats, {0: q0, 1: q0.T, 2: q1, 3: q1.T}


# ---------------------------------------------------------------------------
# 1. Static AST & Contract Invariants
# ---------------------------------------------------------------------------


def test_ast_zero_bare_assert_and_no_pickle_in_substrate() -> None:
    """Enforce zero bare assert, zero pickle, and zero torch.load across src/ghost/substrate/."""
    py_files = sorted(_SUBSTRATE_DIR.glob("*.py"))
    assert len(py_files) >= 4, f"Expected >= 4 substrate modules, found {py_files}."

    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_path))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), (
                f"Bare assert statement found in {py_path.name} at line {node.lineno}."
            )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pickle", f"Forbidden pickle import in {py_path.name}."
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle", (
                    f"Forbidden pickle import in {py_path.name}."
                )
            elif isinstance(node, ast.Attribute):
                if (
                    node.attr == "load"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "torch"
                ):
                    raise AssertionError(f"Forbidden torch.load call in {py_path.name}:{node.lineno}.")


# ---------------------------------------------------------------------------
# 2. OFAT Hyperparameter Wiring Tests
# ---------------------------------------------------------------------------


def test_sheaf_hopfield_ofat_every_hyperparameter_changes_output() -> None:
    """Every SheafHopfieldConfig hyperparameter must measurably change forward_states output."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=24, k_ring=2)
    coords = np.stack([np.cos(angles), np.sin(angles), np.cos(2.0 * angles), np.sin(2.0 * angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=coords
    )

    gen = torch.Generator(device="cpu").manual_seed(123)
    q_states = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    q_aff = torch.softmax(torch.randn((8, 24), generator=gen, dtype=torch.float32), dim=-1)

    base_cfg = SheafHopfieldConfig(
        n_steps=4,
        dt=0.25,
        sheaf_weight=1.0,
        hopfield_beta=4.0,
        hopfield_weight=0.5,
        liquid_alpha=0.5,
        transport_mode="gauge_rope",
        use_dense_kernel=True,
    )
    base_sub = SheafHopfieldSubstrate(sheaf, anchor_coords=coords, config=base_cfg, seed=0)
    base_out = base_sub.forward_states(q_states, q_aff)

    perturbations = [
        ("n_steps", SheafHopfieldConfig(**{**base_cfg.to_dict(), "n_steps": 8})),
        ("dt", SheafHopfieldConfig(**{**base_cfg.to_dict(), "dt": 0.6})),
        ("sheaf_weight", SheafHopfieldConfig(**{**base_cfg.to_dict(), "sheaf_weight": 2.5})),
        ("hopfield_beta", SheafHopfieldConfig(**{**base_cfg.to_dict(), "hopfield_beta": 12.0})),
        ("hopfield_weight", SheafHopfieldConfig(**{**base_cfg.to_dict(), "hopfield_weight": 1.8})),
        ("liquid_alpha", SheafHopfieldConfig(**{**base_cfg.to_dict(), "liquid_alpha": 2.5})),
        ("transport_mode_scalar", SheafHopfieldConfig(**{**base_cfg.to_dict(), "transport_mode": "scalar"})),
        ("transport_mode_identity", SheafHopfieldConfig(**{**base_cfg.to_dict(), "transport_mode": "identity"})),
    ]

    for label, cfg in perturbations:
        sub = SheafHopfieldSubstrate(sheaf, anchor_coords=coords, config=cfg, seed=0)
        out = sub.forward_states(q_states, q_aff)
        diff = float(torch.max(torch.abs(out - base_out)).item())
        assert math.isfinite(diff) and diff > 1e-4, (
            f"OFAT perturbation {label!r} failed to measurably change output (max_abs_diff={diff:.3e})."
        )

    # Dense vs sparse kernel equivalence check.
    sparse_cfg = SheafHopfieldConfig(**{**base_cfg.to_dict(), "use_dense_kernel": False})
    sparse_sub = SheafHopfieldSubstrate(sheaf, anchor_coords=coords, config=sparse_cfg, seed=0)
    sparse_out = sparse_sub.forward_states(q_states, q_aff)
    dense_sparse_diff = float(torch.max(torch.abs(base_out - sparse_out)).item())
    assert dense_sparse_diff < 1e-5, f"Dense/sparse mismatch: {dense_sparse_diff:.3e}"


def test_action_transport_ofat_hyperparameters_and_mode_consistency() -> None:
    """Every ActionTransportConfig hyperparameter must measurably affect behavior."""
    states, trans_arr, action_labels, anchor_ids, _ = _build_toy_stack_world(max_depth=2)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=11)
    sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=11,
    )

    init_x = torch.from_numpy(feats[[0, 1, 2, 0]].astype(np.float32))
    seqs = torch.tensor([[0, 2, 3], [1, 0, -1], [3, 2, 0], [2, 0, 1]], dtype=torch.long)

    cfg_hh = ActionTransportConfig(
        stalk_dim=16, transport_mode="householder", damping=0.0, readout_temperature=8.0
    )
    cfg_orth = ActionTransportConfig(
        stalk_dim=16, transport_mode="orthogonal", damping=0.0, readout_temperature=8.0
    )
    cfg_damp = ActionTransportConfig(
        stalk_dim=16, transport_mode="householder", damping=0.5, readout_temperature=8.0
    )
    cfg_temp = ActionTransportConfig(
        stalk_dim=16, transport_mode="householder", damping=0.0, readout_temperature=2.0
    )
    cfg_diff4 = ActionTransportConfig(
        stalk_dim=16, transport_mode="scalar_diffusion", n_diffusion_steps=2, damping=0.0
    )
    cfg_diff10 = ActionTransportConfig(
        stalk_dim=16, transport_mode="scalar_diffusion", n_diffusion_steps=8, damping=0.0
    )

    ex_hh = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_hh)
    ex_orth = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_orth)
    ex_damp = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_damp)
    ex_temp = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_temp)
    ex_diff4 = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_diff4)
    ex_diff10 = ActionTypedSheafExecutor(sheaf, anchor_states=feats, config=cfg_diff10)

    out_hh = ex_hh.rollout_sequence(init_x, seqs)
    out_orth = ex_orth.rollout_sequence(init_x, seqs)
    out_damp = ex_damp.rollout_sequence(init_x, seqs)
    out_diff4 = ex_diff4.rollout_sequence(init_x, seqs)
    out_diff10 = ex_diff10.rollout_sequence(init_x, seqs)

    # Householder and orthogonal modes must match closely when action_transforms == product(H_k).
    assert float(torch.max(torch.abs(out_hh - out_orth)).item()) < 1e-4

    # OFAT checks: damping, transport_mode (scalar_diffusion), n_diffusion_steps, readout_temperature.
    assert float(torch.max(torch.abs(out_hh - out_damp)).item()) > 1e-2
    assert float(torch.max(torch.abs(out_hh - out_diff4)).item()) > 1e-2
    assert float(torch.max(torch.abs(out_diff4 - out_diff10)).item()) > 1e-3

    res_t8 = ex_hh.predict_mode1_from_actions(init_x, seqs)
    res_t2 = ex_temp.predict_mode1_from_actions(init_x, seqs)
    assert float(torch.max(torch.abs(res_t8.anchor_probs - res_t2.anchor_probs)).item()) > 1e-2


# ---------------------------------------------------------------------------
# 3. Extreme-Scale (+-1e2 .. +-1e4) Stability (Forward & Backward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e2, 1e3, 1e4])
def test_extreme_scale_stability_forward_and_backward(scale: float) -> None:
    """Zero NaN/Inf at extreme input scales across SheafHopfield, ActionTransport, and Mode 2."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=20, k_ring=2)
    coords = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=coords
    )
    sub = SheafHopfieldSubstrate(sheaf, anchor_coords=coords, seed=0)

    gen = torch.Generator(device="cpu").manual_seed(99)
    q_states = torch.randn((6, 16), generator=gen) * scale
    q_aff = torch.randn((6, 20), generator=gen) * scale
    out_sub = sub.forward_states(q_states, q_aff)
    assert bool(torch.all(torch.isfinite(out_sub)).item())

    # Mode 1 + Trap-1 baseline at extreme scale.
    u_anc = torch.randn((20, 6), generator=gen) * scale
    y_anc = torch.randn((20, 2), generator=gen) * 10.0
    u_qry = torch.randn((8, 6), generator=gen) * scale
    m1 = sub.execute_mode1_zero_grad(u_anc, y_anc, u_qry)
    raw = sub.evaluate_raw_input_kernel_baseline(u_anc, y_anc, u_qry)
    assert bool(torch.all(torch.isfinite(m1.predictions)).item())
    assert bool(torch.all(torch.isfinite(m1.query_states)).item())
    assert bool(torch.all(torch.isfinite(raw.predictions)).item())

    # Mode 2 forward + backward on SheafHopfieldSubstrate.
    trunk_cfg = GhostSubstrateTrunkConfig(
        input_dim=6, stalk_dim=16, output_dim=2, hidden_dim=32, task_type="regression"
    )
    model = GhostSubstrateTrunkModel(sub, trunk_cfg)
    x_ext = (torch.randn((6, 6), generator=gen) * scale).requires_grad_(True)
    y_pred = model(x_ext)
    assert bool(torch.all(torch.isfinite(y_pred)).item())
    loss = (y_pred ** 2).mean()
    loss.backward()
    assert x_ext.grad is not None and bool(torch.all(torch.isfinite(x_ext.grad)).item())
    for p in model.trainable_boundary_parameters():
        assert p.grad is not None and bool(torch.all(torch.isfinite(p.grad)).item())

    # ActionTypedSheafExecutor forward + Mode 2 backward at extreme scale.
    states, trans_arr, action_labels, anchor_ids, _ = _build_toy_stack_world(max_depth=2)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=3)
    act_sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_ext",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=3,
    )
    for mode in ("householder", "orthogonal", "scalar_diffusion"):
        ex = ActionTypedSheafExecutor(
            act_sheaf,
            anchor_states=feats,
            config=ActionTransportConfig(stalk_dim=16, transport_mode=mode),
        )
        init_ext = torch.randn((5, 16), generator=gen) * scale
        seqs = torch.tensor([[0, 2], [2, 3], [0, 1], [2, 0], [0, -1]], dtype=torch.long)
        rolled = ex.rollout_sequence(init_ext, seqs)
        assert bool(torch.all(torch.isfinite(rolled)).item())
        pred_m1 = ex.predict_mode1_from_actions(init_ext, seqs)
        assert bool(torch.all(torch.isfinite(pred_m1.anchor_probs)).item())

    ex_hh = ActionTypedSheafExecutor(
        act_sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="householder"),
    )
    cls_cfg = GhostSubstrateTrunkConfig(
        input_dim=4, stalk_dim=16, output_dim=7, hidden_dim=32, task_type="classification"
    )
    cls_model = GhostSubstrateTrunkModel(ex_hh, cls_cfg)
    x_act_ext = torch.randn((5, 4), generator=gen) * scale
    seqs = torch.tensor([[0, 2], [2, 3], [0, 1], [2, 0], [0, -1]], dtype=torch.long)
    logits = cls_model(x_act_ext, action_sequences=seqs)
    assert bool(torch.all(torch.isfinite(logits)).item())
    cls_loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3, 4], dtype=torch.long))
    cls_loss.backward()
    for p in cls_model.trainable_boundary_parameters():
        assert p.grad is not None and bool(torch.all(torch.isfinite(p.grad)).item())


# ---------------------------------------------------------------------------
# 4. Exact safetensors Roundtrip (max_abs_diff == 0.0)
# ---------------------------------------------------------------------------


def test_safetensors_roundtrip_exact_zero_diff(tmp_path: Path) -> None:
    """Both substrates must serialize/deserialize via safetensors with max_abs_diff == 0.0."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=20, k_ring=2)
    coords = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    targets = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=coords
    )
    sub = SheafHopfieldSubstrate(sheaf, anchor_coords=coords, anchor_targets=targets, seed=5)
    sub_path = tmp_path / "sheaf_hopfield.safetensors"
    save_substrate_safetensors(sub, sub_path)
    loaded_sub = load_substrate_safetensors(sub_path)

    assert loaded_sub.config == sub.config
    assert loaded_sub.world_id == sub.world_id
    for k, v in sub.state_dict().items():
        lv = loaded_sub.state_dict()[k]
        assert tuple(lv.shape) == tuple(v.shape)
        if v.numel() > 0:
            assert float(torch.max(torch.abs(lv.float() - v.float())).item()) == 0.0

    gen = torch.Generator(device="cpu").manual_seed(42)
    qs = torch.randn((4, 16), generator=gen)
    qa = torch.softmax(torch.randn((4, 20), generator=gen), dim=-1)
    out1 = sub.forward_states(qs, qa)
    out2 = loaded_sub.forward_states(qs, qa)
    assert float(torch.max(torch.abs(out1 - out2)).item()) == 0.0

    # ActionTypedSheafExecutor roundtrip
    states, trans_arr, action_labels, anchor_ids, _ = _build_toy_stack_world(max_depth=2)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=9)
    act_sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_ser",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=9,
    )
    ex = ActionTypedSheafExecutor(act_sheaf, anchor_states=feats)
    ex_path = tmp_path / "action_executor.safetensors"
    save_executor_safetensors(ex, ex_path)
    loaded_ex = load_executor_safetensors(ex_path)

    assert loaded_ex.config == ex.config
    assert loaded_ex.action_labels == ex.action_labels
    for k, v in ex.state_dict().items():
        lv = loaded_ex.state_dict()[k]
        assert tuple(lv.shape) == tuple(v.shape)
        if v.numel() > 0:
            assert float(torch.max(torch.abs(lv.float() - v.float())).item()) == 0.0

    seqs = torch.tensor([[0, 2, 3], [2, 0, 1]], dtype=torch.long)
    r1 = ex.predict_mode1_from_actions(torch.tensor([0, 0]), seqs)
    r2 = loaded_ex.predict_mode1_from_actions(torch.tensor([0, 0]), seqs)
    assert float(torch.max(torch.abs(r1.final_states - r2.final_states)).item()) == 0.0
    assert float(torch.max(torch.abs(r1.anchor_probs - r2.anchor_probs)).item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Mode 1 Scientific Toy Tests (Non-Commutative Stack & Distorted Manifold)
# ---------------------------------------------------------------------------


def test_mode1_noncommutative_stack_householder_beats_scalar_diffusion() -> None:
    """On a non-commutative Dyck-2 stack automaton, Householder transport must crush scalar_diffusion."""
    states, trans_arr, action_labels, anchor_ids, state_to_idx = _build_toy_stack_world(max_depth=3)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=21)

    sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_stack",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=21,
    )
    assert sheaf.commutator_norm() > 0.1, (
        f"Expected non-commutative stack sheaf (commutator_norm={sheaf.commutator_norm():.4f})."
    )

    # Generate valid multi-step test trajectories starting from empty stack ().
    rng = np.random.default_rng(1234)
    seq_len = 5
    n_queries = 64
    action_seqs = np.full((n_queries, seq_len), -1, dtype=np.int64)
    target_indices = np.zeros(n_queries, dtype=np.int64)

    for q in range(n_queries):
        cur: tuple[int, ...] = ()
        for t in range(seq_len):
            valid_acts: list[tuple[int, tuple[int, ...]]] = []
            if len(cur) < 3:
                valid_acts.append((0, cur + (0,)))
                valid_acts.append((2, cur + (1,)))
            if len(cur) > 0:
                if cur[-1] == 0:
                    valid_acts.append((1, cur[:-1]))
                else:
                    valid_acts.append((3, cur[:-1]))
            pick = int(rng.integers(0, len(valid_acts)))
            act, cur = valid_acts[pick]
            action_seqs[q, t] = act
        target_indices[q] = state_to_idx[cur]

    init_idx = np.zeros(n_queries, dtype=np.int64)

    ex_hh = ActionTypedSheafExecutor(
        sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="householder"),
    )
    ex_scalar = ActionTypedSheafExecutor(
        sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="scalar_diffusion", n_diffusion_steps=4),
    )

    res_hh = ex_hh.predict_mode1_from_actions(init_idx, action_seqs)
    res_scalar = ex_scalar.predict_mode1_from_actions(init_idx, action_seqs)

    acc_hh = float(np.mean(res_hh.predicted_anchor_indices.numpy() == target_indices))
    acc_scalar = float(np.mean(res_scalar.predicted_anchor_indices.numpy() == target_indices))

    assert acc_hh >= 0.90, f"Expected near-exact Householder stack accuracy, got {acc_hh:.3f}."
    assert (acc_hh - acc_scalar) >= 0.40, (
        f"Householder ({acc_hh:.3f}) must beat scalar_diffusion ({acc_scalar:.3f}) by >= +0.40."
    )


def test_mode1_action_transport_teacher_free_without_external_anchor_states() -> None:
    """ActionTypedSheafExecutor(sheaf, anchor_states=None) works 0-grad on Z_11 and Dyck-2."""
    # Abelian Z_11 cycle with all shift actions
    p = 11
    trans_z = np.asarray(
        [(s, a, (s + a) % p) for s in range(p) for a in range(p)],
        dtype=np.int64,
    )
    sheaf_z = build_action_typed_transition_sheaf(
        world_id="toy_z11",
        anchor_ids=np.arange(p, dtype=np.int64),
        transitions=trans_z,
        action_labels=tuple(f"add_{a}" for a in range(p)),
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=None,
        seed=5,
    )
    ex_z = ActionTypedSheafExecutor(
        sheaf_z,
        anchor_states=None,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="householder"),
        seed=5,
    )
    init_s = np.array([s for s in range(p) for _ in range(p)], dtype=np.int64)
    act_s = np.array([[a] for _ in range(p) for a in range(p)], dtype=np.int64)
    tgt_s = np.array([(s + a) % p for s in range(p) for a in range(p)], dtype=np.int64)
    res_z = ex_z.predict_mode1_from_actions(init_s, act_s)
    acc_z = float(np.mean(res_z.predicted_anchor_indices.numpy() == tgt_s))
    assert acc_z == 1.0, f"Expected exact Z_11 accuracy=1.0, got {acc_z:.4f}."

    # Non-commutative stack with anchor_states=None (pure teacher-free basis)
    states, trans_arr, action_labels, anchor_ids, state_to_idx = _build_toy_stack_world(max_depth=3)
    sheaf_s = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_auto_basis",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=None,
        seed=5,
    )
    ex_s = ActionTypedSheafExecutor(
        sheaf_s,
        anchor_states=None,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="householder"),
        seed=5,
    )
    ex_s_scalar = ActionTypedSheafExecutor(
        sheaf_s,
        anchor_states=None,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="scalar_diffusion"),
        seed=5,
    )
    rng = np.random.default_rng(777)
    n_q = 48
    seqs = np.zeros((n_q, 4), dtype=np.int64)
    tgts = np.zeros(n_q, dtype=np.int64)
    for q in range(n_q):
        cur: tuple[int, ...] = ()
        for t in range(4):
            valid: list[tuple[int, tuple[int, ...]]] = []
            if len(cur) < 3:
                valid.append((0, cur + (0,)))
                valid.append((2, cur + (1,)))
            if len(cur) > 0:
                valid.append((1 if cur[-1] == 0 else 3, cur[:-1]))
            act, cur = valid[int(rng.integers(0, len(valid)))]
            seqs[q, t] = act
        tgts[q] = state_to_idx[cur]
    acc_hh = float(np.mean(ex_s.predict_mode1_from_actions(np.zeros(n_q, dtype=np.int64), seqs).predicted_anchor_indices.numpy() == tgts))
    acc_sc = float(np.mean(ex_s_scalar.predict_mode1_from_actions(np.zeros(n_q, dtype=np.int64), seqs).predicted_anchor_indices.numpy() == tgts))
    assert acc_hh >= 0.85, f"Teacher-free stack Householder acc too low: {acc_hh:.3f}."
    assert (acc_hh - acc_sc) >= 0.40, f"Expected >= +0.40 gap over scalar_diffusion ({acc_hh:.3f} vs {acc_sc:.3f})."


def test_mode1_continuous_matched_beats_rewired_on_distorted_s1() -> None:
    """On a noisy S^1 view, matched SheafHopfield must beat a degree-preserving rewired null."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=48, k_ring=2)
    clean_xy = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf_matched = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=clean_xy
    )
    sheaf_rewired = make_rewired_null_sheaf(sheaf_matched, mode="degree_preserving", seed=77)

    rng = np.random.default_rng(55)
    # Distorted view: true signal + 8 high-noise nuisance dims.
    anchor_inputs = np.concatenate(
        [clean_xy + 0.15 * rng.standard_normal(clean_xy.shape), 0.8 * rng.standard_normal((48, 8))],
        axis=1,
    )
    q_angles = rng.uniform(0.0, 2.0 * math.pi, size=40)
    q_targets = np.stack([np.cos(q_angles), np.sin(q_angles)], axis=1)
    query_inputs = np.concatenate(
        [q_targets + 0.15 * rng.standard_normal(q_targets.shape), 0.8 * rng.standard_normal((40, 8))],
        axis=1,
    )

    sub_matched = SheafHopfieldSubstrate(sheaf_matched, anchor_coords=None, seed=0)
    sub_rewired = SheafHopfieldSubstrate(sheaf_rewired, anchor_coords=None, seed=0)

    res_matched = sub_matched.execute_mode1_zero_grad(anchor_inputs, clean_xy, query_inputs)
    res_rewired = sub_rewired.execute_mode1_zero_grad(anchor_inputs, clean_xy, query_inputs)
    res_raw = sub_matched.evaluate_raw_input_kernel_baseline(anchor_inputs, clean_xy, query_inputs)

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / ss_tot

    r2_matched = _r2(q_targets, res_matched.predictions.numpy())
    r2_rewired = _r2(q_targets, res_rewired.predictions.numpy())
    r2_raw = _r2(q_targets, res_raw.predictions.numpy())
    assert r2_matched > r2_raw + 0.05, (
        f"Matched Mode 1 R^2 ({r2_matched:.3f}) should beat raw_input_kernel ({r2_raw:.3f}) by > +0.05."
    )
    assert r2_matched > r2_rewired + 0.20, (
        f"Matched Mode 1 R^2 ({r2_matched:.3f}) should beat rewired null ({r2_rewired:.3f})."
    )


# ---------------------------------------------------------------------------
# 6. Mode 2 Frozen-Substrate Contract & Boundary Training
# ---------------------------------------------------------------------------


def test_mode2_frozen_substrate_contract_and_boundary_training() -> None:
    """Verify substrate and anchored harmonic head remain strictly frozen during Mode 2 training."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=24, k_ring=2)
    clean_xy = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=clean_xy
    )
    sub = SheafHopfieldSubstrate(sheaf, anchor_coords=clean_xy, seed=0)
    # Attach a dummy parameter to verify freeze_substrate catches and freezes nn.Parameters too.
    sub.register_parameter("_dummy_frozen_param", torch.nn.Parameter(torch.ones(2)))

    cfg = GhostSubstrateTrunkConfig(
        input_dim=4,
        stalk_dim=16,
        output_dim=2,
        hidden_dim=32,
        task_type="regression",
        use_anchored_harmonic_head=True,
        freeze_substrate=True,
    )
    model = GhostSubstrateTrunkModel(sub, cfg)

    assert all(not p.requires_grad for p in model.substrate.parameters())
    assert all(not p.requires_grad for p in model.output_head.parameters())
    trainable = model.trainable_boundary_parameters()
    assert len(trainable) > 0
    summary = model.parameter_count_summary()
    assert summary["total_trainable_params"] == summary["trainable_boundary_params"]
    assert summary["frozen_head_params"] > 0

    head_before = model.output_head.head.weight.detach().clone()
    opt = torch.optim.Adam(trainable, lr=1e-2)
    x_train = torch.randn((16, 4))
    y_train = torch.randn((16, 2))
    model.train()
    assert not model.substrate.training
    assert not model.output_head.training

    for _ in range(3):
        opt.zero_grad()
        pred, feats = model.forward_with_features(x_train)
        assert "ghost_latent" in feats and "latent" in feats
        loss = torch.nn.functional.mse_loss(pred, y_train)
        loss.backward()
        opt.step()

    assert torch.equal(head_before, model.output_head.head.weight)

    # Tampering with substrate requires_grad must trip the contract check.
    sub._dummy_frozen_param.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Frozen-substrate contract violated"):
        model.verify_frozen_substrate_contract()


def test_validation_rejects_bad_configs_and_inputs() -> None:
    """Invalid hyperparameters or non-finite inputs must raise ValueError (never bare assert)."""
    with pytest.raises(ValueError):
        SheafHopfieldConfig(n_steps=0)
    with pytest.raises(ValueError):
        SheafHopfieldConfig(dt=-0.1)
    with pytest.raises(ValueError):
        SheafHopfieldConfig(transport_mode="unknown")
    with pytest.raises(ValueError):
        ActionTransportConfig(stalk_dim=1)
    with pytest.raises(ValueError):
        ActionTransportConfig(transport_mode="bad_mode")
    with pytest.raises(ValueError):
        GhostSubstrateTrunkConfig(
            input_dim=4, stalk_dim=16, output_dim=4, task_type="classification", use_target_norm=True
        )
    with pytest.raises(ValueError):
        ActionTransportConfig(stalk_dim=16, execution_backend="invalid_backend")
    with pytest.raises(ValueError):
        GhostSubstrateTrunkConfig(input_dim=4, stalk_dim=16, output_dim=2, boundary_mode="invalid")


# ---------------------------------------------------------------------------
# 7. Phase G-0.5: Exact Cache/Fusion Equivalence, Geometric Boundary & Hopfield Readout
# ---------------------------------------------------------------------------


def test_g05_anchor_cache_and_action_backends_exact_equivalence() -> None:
    """Cached anchor trajectory and k-gram/batched_gemm backends must match references (< 1e-5)."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=24, k_ring=2)
    coords = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=coords
    )

    sub_cached = SheafHopfieldSubstrate(
        sheaf,
        anchor_coords=coords,
        config=SheafHopfieldConfig(n_steps=5, dt=0.25, cache_anchor_trajectory=True),
        seed=0,
    )
    sub_uncached = SheafHopfieldSubstrate(
        sheaf,
        anchor_coords=coords,
        config=SheafHopfieldConfig(n_steps=5, dt=0.25, cache_anchor_trajectory=False),
        seed=0,
    )
    gen = torch.Generator(device="cpu").manual_seed(42)
    q_states = torch.randn((10, 16), generator=gen)
    q_aff = torch.softmax(torch.randn((10, 24), generator=gen), dim=-1)
    with torch.no_grad():
        z_c, p_c = sub_cached.forward_states_with_beliefs(q_states, q_aff)
        z_u, p_u = sub_uncached.forward_states_with_beliefs(q_states, q_aff)
    assert float(torch.max(torch.abs(z_c - z_u)).item()) < 1e-6
    assert float(torch.max(torch.abs(p_c - p_u)).item()) < 1e-6

    # Discrete backends: sequential vs kgram vs batched_gemm vs auto
    states, trans_arr, action_labels, anchor_ids, _ = _build_toy_stack_world(max_depth=2)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=17)
    act_sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_equiv",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=17,
    )
    init_x = torch.from_numpy(feats[[0, 1, 2, 0, 3, 4]].astype(np.float32))
    seqs = torch.tensor(
        [
            [0, 2, 3, 1, -1, 0, 1],
            [1, 0, -1, 2, 3, -1, -1],
            [3, 2, 0, 1, 2, 3, 0],
            [2, 0, 1, 3, 0, 2, -1],
            [0, 1, 2, 3, 0, 1, 2],
            [-1, -1, 0, 2, -1, 3, 1],
        ],
        dtype=torch.long,
    )
    ex_seq = ActionTypedSheafExecutor(
        act_sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(
            stalk_dim=16, transport_mode="orthogonal", execution_backend="sequential"
        ),
    )
    ex_kgram = ActionTypedSheafExecutor(
        act_sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(
            stalk_dim=16, transport_mode="orthogonal", fusion_block_size=3, execution_backend="kgram"
        ),
    )
    ex_gemm = ActionTypedSheafExecutor(
        act_sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(
            stalk_dim=16, transport_mode="orthogonal", execution_backend="batched_gemm"
        ),
    )
    assert ex_kgram.resolved_execution_backend == "kgram"
    assert ex_kgram.resolved_fusion_block_size == 3
    assert ex_gemm.resolved_execution_backend == "batched_gemm"
    with torch.no_grad():
        ref = ex_seq.rollout_sequence(init_x, seqs)
        out_k = ex_kgram.rollout_sequence(init_x, seqs)
        out_g = ex_gemm.rollout_sequence(init_x, seqs)
    assert float(torch.max(torch.abs(ref - out_k)).item()) < 1e-5
    assert float(torch.max(torch.abs(ref - out_g)).item()) < 1e-5


def test_g05_geometric_boundary_and_hopfield_readout_stability() -> None:
    """Verify GeometricAttachmentBoundary + Dirichlet loss and residual Hopfield readout stability."""
    ghost, angles = _make_circle_ghost_graph(n_nodes=24, k_ring=2)
    clean_xy = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sheaf = lift_ghost_graph_to_sheaf(
        ghost, stalk_dim=16, transport_kind="gauge_rope", anchor_embeddings=clean_xy
    )
    sub = SheafHopfieldSubstrate(sheaf, anchor_coords=None, seed=0)

    rng = np.random.default_rng(123)
    x_ghost = np.concatenate([clean_xy, 1.5 * rng.standard_normal((24, 6))], axis=1).astype(np.float32)

    geo_cfg = GhostSubstrateTrunkConfig(
        input_dim=8,
        stalk_dim=16,
        output_dim=2,
        hidden_dim=32,
        task_type="regression",
        boundary_mode="geometric",
        dirichlet_reg_weight=0.05,
        residual_scale=0.0,
    )
    model = GhostSubstrateTrunkModel(sub, geo_cfg)
    model.set_input_stats(x_ghost.mean(axis=0), x_ghost.std(axis=0) + 1e-3)
    model.set_geometric_anchors(x_ghost)

    # Geometric boundary must have strictly input_dim + 1 + gauge_align params (far thinner than MLP).
    counts = model.parameter_count_summary()
    assert counts["trainable_boundary_params"] == (8 + 1) + (16 * 16 + 16)

    for scale in (1.0, 1e2, 1e4):
        x_in = (torch.randn((6, 8)) * scale).requires_grad_(True)
        out = model(x_in)
        reg = model.boundary_regularization_loss()
        assert bool(torch.all(torch.isfinite(out)).item())
        assert bool(torch.isfinite(reg).item()) and float(reg.item()) >= 0.0
        loss = (out**2).mean() + reg
        loss.backward()
        assert x_in.grad is not None and bool(torch.all(torch.isfinite(x_in.grad)).item())
        for p in model.trainable_boundary_parameters():
            assert p.grad is not None and bool(torch.all(torch.isfinite(p.grad)).item())
            p.grad = None

    # Discrete residual Hopfield readout stability with use_input_boundary=False
    states, trans_arr, action_labels, anchor_ids, _ = _build_toy_stack_world(max_depth=2)
    feats, _ = _make_orthogonal_stack_features(states, stalk_dim=16, seed=19)
    act_sheaf = build_action_typed_transition_sheaf(
        world_id="toy_dyck2_hop",
        anchor_ids=anchor_ids,
        transitions=trans_arr,
        action_labels=action_labels,
        stalk_dim=16,
        transport_kind="householder",
        n_householder=16,
        state_features=feats,
        seed=19,
    )
    ex = ActionTypedSheafExecutor(
        act_sheaf,
        anchor_states=feats,
        config=ActionTransportConfig(stalk_dim=16, transport_mode="orthogonal"),
    )
    hop_cfg = GhostSubstrateTrunkConfig(
        input_dim=4,
        stalk_dim=16,
        output_dim=7,
        task_type="classification",
        use_input_boundary=False,
        use_hopfield_readout=True,
        hopfield_readout_beta=10.0,
    )
    hop_model = GhostSubstrateTrunkModel(ex, hop_cfg)
    init_idx = torch.zeros((4,), dtype=torch.long)
    seqs = torch.tensor([[0, 2], [2, 3], [0, 1], [2, 0]], dtype=torch.long)
    logits = hop_model(init_idx, action_sequences=seqs)
    assert bool(torch.all(torch.isfinite(logits)).item())
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3], dtype=torch.long))
    loss.backward()
    for p in hop_model.trainable_boundary_parameters():
        assert p.grad is not None and bool(torch.all(torch.isfinite(p.grad)).item())
