"""Strict unit, contract, anti-shortcut, and 2-mode benchmark tests for M7C-1 (R7C1-1 .. R7C1-5)."""

from __future__ import annotations

import ast
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ghost.bodies.numeric_mlp import NumericMLPBody
from ghost.bodies.registry import compute_mse, compute_r2
from ghost.core.types import GhostGraph, ObservationView
from ghost.genesis import (
    ConditionalWeightDiffusion,
    GhostConditionConfig,
    GhostConditioner,
    ParamSpec,
    WeightDiffusionConfig,
    WeightDiffusionTrainResult,
    WeightManifest,
    align_mlp_state_dict_to_reference,
    align_mlp_to_reference,
    build_weight_manifest,
    extract_ghost_condition_vector,
    pack_model_weights,
    solve_linear_sum_assignment,
    unpack_model_weights,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GENESIS_DIR = _REPO_ROOT / "src" / "ghost" / "genesis"
_M7C1_FILES = (
    _GENESIS_DIR / "conditioning.py",
    _GENESIS_DIR / "weight_codec.py",
    _GENESIS_DIR / "weight_diffusion.py",
)


# ---------------------------------------------------------------------------
# Synthetic graph & permutation helpers
# ---------------------------------------------------------------------------


def _make_ring_ghost(
    *,
    n_nodes: int = 32,
    k_half: int = 2,
    seed: int = 0,
    world_id: str = "synthetic_world_a",
    source_ids: tuple[str, ...] = ("src_1", "src_2"),
    calibrated_score: float = 0.82,
    null_mean: float = 0.08,
    null_std: float = 0.02,
) -> GhostGraph:
    """Create a 1D ring-neighborhood synthetic GhostGraph."""
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(n_nodes):
        for step in range(1, k_half + 1):
            for nb in ((i + step) % n_nodes, (i - step) % n_nodes):
                edges.append((i, nb))
                base_w = 0.90 if step == 1 else 0.55
                weights.append(float(np.clip(base_w + rng.normal(0.0, 0.03), 0.1, 1.5)))
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=source_ids,
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=float(null_mean + rng.normal(0.0, 0.002)),
        null_baseline_std=float(max(1e-4, null_std + rng.normal(0.0, 0.001))),
        calibrated_alignment_score=float(calibrated_score + rng.normal(0.0, 0.01)),
    )


def _make_clustered_ghost(
    *,
    n_nodes: int = 32,
    n_clusters: int = 4,
    seed: int = 100,
    world_id: str = "synthetic_world_b",
    source_ids: tuple[str, ...] = ("src_x", "src_y"),
    calibrated_score: float = 0.45,
    null_mean: float = 0.15,
    null_std: float = 0.04,
) -> GhostGraph:
    """Create a dense multi-cluster + sparse-bridge synthetic GhostGraph."""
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
                    weights.append(float(np.clip(0.35 + rng.normal(0.0, 0.04), 0.05, 1.0)))

    # Add a few cross-cluster bridges so topology differs clearly from a ring.
    for c in range(n_clusters):
        u = c * cluster_size
        v = ((c + 1) % n_clusters) * cluster_size + 1
        edges.append((u, v))
        weights.append(float(np.clip(0.20 + rng.normal(0.0, 0.02), 0.05, 1.0)))
        edges.append((v, u))
        weights.append(float(np.clip(0.20 + rng.normal(0.0, 0.02), 0.05, 1.0)))

    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=source_ids,
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=float(null_mean + rng.normal(0.0, 0.002)),
        null_baseline_std=float(max(1e-4, null_std + rng.normal(0.0, 0.001))),
        calibrated_alignment_score=float(calibrated_score + rng.normal(0.0, 0.01)),
    )


def _permute_ghost_nodes(ghost: GhostGraph, perm: np.ndarray) -> GhostGraph:
    """Return an isomorphic GhostGraph with node indices permuted by ``perm`` (old -> new)."""
    adj = ghost.adjacency_indices
    new_adj = np.stack([perm[adj[:, 0]], perm[adj[:, 1]]], axis=1)
    # Also permute edge order to ensure edge-order invariance.
    edge_order = np.argsort(new_adj[:, 0] * ghost.n_anchors + new_adj[:, 1])
    return GhostGraph(
        world_id=ghost.world_id,
        anchor_ids=ghost.anchor_ids,
        source_ids=ghost.source_ids,
        adjacency_indices=new_adj[edge_order],
        edge_weights=ghost.edge_weights[edge_order],
        null_baseline_mean=ghost.null_baseline_mean,
        null_baseline_std=ghost.null_baseline_std,
        calibrated_alignment_score=ghost.calibrated_alignment_score,
    )


def _permute_mlp_hidden_layers(
    model: nn.Module,
    chain: tuple[str, ...],
    rng: np.random.Generator,
) -> None:
    """In-place apply known random permutations to all hidden layers in ``chain``."""
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    perms: list[np.ndarray] = []
    for idx in range(len(chain) - 1):
        mod = model.get_submodule(chain[idx])
        assert isinstance(mod, nn.Linear)
        perms.append(rng.permutation(mod.out_features).astype(np.int64))

    for idx, lname in enumerate(chain):
        w_key = f"{lname}.weight"
        b_key = f"{lname}.bias"
        w = state[w_key]
        if idx > 0:
            prev_p = torch.as_tensor(perms[idx - 1], dtype=torch.long)
            w = w.index_select(1, prev_p)
        if idx < len(chain) - 1:
            curr_p = torch.as_tensor(perms[idx], dtype=torch.long)
            w = w.index_select(0, curr_p)
            if b_key in state:
                state[b_key] = state[b_key].index_select(0, curr_p)
        state[w_key] = w.contiguous()
    model.load_state_dict(state, strict=True)


def _collect_object_arrays(root: Any, *, max_depth: int = 8) -> list[tuple[str, Any]]:
    """Recursively walk an object's ``__dict__`` / containers to audit stored arrays & graphs."""
    found: list[tuple[str, Any]] = []
    visited: set[int] = set()

    def _walk(obj: Any, path: str, depth: int) -> None:
        if depth > max_depth:
            return
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)

        if isinstance(obj, (np.ndarray, torch.Tensor, GhostGraph)):
            found.append((path, obj))
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}[{k!r}]", depth + 1)
            return
        if isinstance(obj, (list, tuple, set)):
            for idx, v in enumerate(obj):
                _walk(v, f"{path}[{idx}]", depth + 1)
            return
        if hasattr(obj, "__dict__"):
            for attr, val in vars(obj).items():
                _walk(val, f"{path}.{attr}", depth + 1)

    _walk(root, "root", 0)
    return found


# ---------------------------------------------------------------------------
# 1. Domain-Agnostic & Anti-Shortcut Static AST Inspection (R7C1-5 #1)
# ---------------------------------------------------------------------------


def test_m7c1_modules_have_no_forbidden_imports_ast() -> None:
    """AST check: conditioning/weight_codec/weight_diffusion never import ghost.worlds or scipy."""
    for filepath in _M7C1_FILES:
        tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("ghost.worlds"), (
                        f"Forbidden import {alias.name!r} in {filepath.name}"
                    )
                    assert not alias.name.startswith("scipy"), (
                        f"Forbidden import {alias.name!r} in {filepath.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("ghost.worlds"), (
                    f"Forbidden from-import {mod!r} in {filepath.name}"
                )
                assert not mod.startswith("scipy"), (
                    f"Forbidden from-import {mod!r} in {filepath.name}"
                )


def test_sample_weights_has_zero_grad_and_no_backward_or_optim_ast() -> None:
    """AST check: sample_weights uses @torch.no_grad() and has ZERO .backward() or torch.optim calls."""
    wd_path = _GENESIS_DIR / "weight_diffusion.py"
    source = wd_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(wd_path))

    sample_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sample_weights":
            sample_fn = node
            break
    assert sample_fn is not None, "sample_weights method not found"

    # Verify @torch.no_grad() decorator is present.
    has_no_grad = False
    for dec in sample_fn.decorator_list:
        dec_src = ast.unparse(dec)
        if "no_grad" in dec_src:
            has_no_grad = True
    assert has_no_grad, "sample_weights must be decorated with @torch.no_grad()"

    # Verify no .backward() call or torch.optim reference inside sample_weights.
    fn_src = ast.unparse(sample_fn)
    assert ".backward(" not in fn_src, "sample_weights must never call .backward()"
    assert "torch.optim" not in fn_src, "sample_weights must never reference torch.optim"
    for node in ast.walk(sample_fn):
        if isinstance(node, ast.Attribute):
            assert node.attr != "backward", "sample_weights must never access .backward"
            assert node.attr != "optim", "sample_weights must never access .optim"


# ---------------------------------------------------------------------------
# 2. GhostConditioner Contract Tests (R7C1-1 / R7C1-5 #2)
# ---------------------------------------------------------------------------


def test_ghost_conditioner_ignores_world_anchor_and_source_ids() -> None:
    """Rewriting world_id, anchor_ids, and source_ids produces bit-identical condition vectors."""
    g1 = _make_ring_ghost(
        n_nodes=24,
        seed=11,
        world_id="world_alpha",
        source_ids=("body_1", "body_2"),
    )
    g2 = GhostGraph(
        world_id="completely_different_world_xyz",
        anchor_ids=np.array([f"anchor_{i:04d}" for i in range(24)]),
        source_ids=("totally_other_src_a", "totally_other_src_b", "extra_src_c"),
        adjacency_indices=g1.adjacency_indices,
        edge_weights=g1.edge_weights,
        null_baseline_mean=g1.null_baseline_mean,
        null_baseline_std=g1.null_baseline_std,
        calibrated_alignment_score=g1.calibrated_alignment_score,
    )

    v1 = extract_ghost_condition_vector(g1)
    v2 = extract_ghost_condition_vector(g2)
    assert v1.dtype == np.float32
    assert v1.ndim == 1
    assert bool(np.all(np.isfinite(v1)))
    assert np.array_equal(v1, v2)

    conditioner = GhostConditioner(GhostConditionConfig(n_eigs=6))
    conditioner.fit([g1, _make_clustered_ghost(n_nodes=24, seed=22)])
    c1 = conditioner.transform(g1)
    c2 = conditioner.transform(g2)
    assert np.array_equal(c1, c2)

    restored = GhostConditioner.from_dict(conditioner.to_dict())
    assert np.array_equal(restored.transform(g1), c1)


def test_ghost_conditioner_node_permutation_invariance_and_structural_separation() -> None:
    """Isomorphic node-permuted graphs match within atol=1e-5; distinct topologies separate clearly."""
    rng = np.random.default_rng(77)
    ring = _make_ring_ghost(n_nodes=28, k_half=2, seed=3)
    clustered = _make_clustered_ghost(n_nodes=28, n_clusters=4, seed=4)

    v_ring = extract_ghost_condition_vector(ring)
    for _ in range(5):
        perm = rng.permutation(ring.n_anchors)
        ring_perm = _permute_ghost_nodes(ring, perm)
        v_perm = extract_ghost_condition_vector(ring_perm)
        np.testing.assert_allclose(v_perm, v_ring, atol=1e-5, rtol=0.0)

    v_clust = extract_ghost_condition_vector(clustered)
    sep_dist = float(np.linalg.norm(v_ring - v_clust))
    assert sep_dist > 0.5, f"Expected clear separation between ring & clustered graphs, got {sep_dist}"


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Hungarian Solver & Canonical Neuron Alignment (R7C1-2 / R7C1-5 #3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(4, 4), (6, 6), (4, 6), (6, 4)])
def test_pure_numpy_hungarian_matches_bruteforce_exact_optimum(shape: tuple[int, int]) -> None:
    """solve_linear_sum_assignment matches exact brute-force permutation optimum on random matrices."""
    rng = np.random.default_rng(1000 + shape[0] * 17 + shape[1])
    n_rows, n_cols = shape
    for _ in range(5):
        cost = rng.uniform(-10.0, 10.0, size=shape)
        row_ind, col_ind = solve_linear_sum_assignment(cost)
        assert row_ind.shape == (min(n_rows, n_cols),)
        assert col_ind.shape == (min(n_rows, n_cols),)
        assert len(set(row_ind.tolist())) == len(row_ind)
        assert len(set(col_ind.tolist())) == len(col_ind)
        solved_cost = float(cost[row_ind, col_ind].sum())

        if n_rows <= n_cols:
            best = min(
                float(sum(cost[r, p[r]] for r in range(n_rows)))
                for p in itertools.permutations(range(n_cols), n_rows)
            )
        else:
            best = min(
                float(sum(cost[p[c], c] for c in range(n_cols)))
                for p in itertools.permutations(range(n_rows), n_cols)
            )
        assert solved_cost == pytest.approx(best, abs=1e-10)


def test_weight_codec_pack_unpack_exact_roundtrip_and_buffers_excluded() -> None:
    """pack/unpack is bit-exact on NumericMLPBody and arbitrary custom nn.Module, excluding buffers."""
    body = NumericMLPBody(
        body_id="codec_test_mlp",
        input_dim=3,
        hidden_dims=(16, 12),
        latent_dim=8,
        output_dim=3,
        init_seed=5,
    )
    manifest = build_weight_manifest(body.model)
    # Buffers (input_mean/std, target_mean/std) must never appear in manifest.
    for buf_name in ("input_mean", "input_std", "target_mean", "target_std"):
        assert buf_name not in manifest.param_names

    # JSON round-trip of WeightManifest.
    manifest_rt = WeightManifest.from_json(manifest.to_json())
    assert manifest_rt == manifest
    assert all(isinstance(s, ParamSpec) for s in manifest_rt.specs)

    packed = pack_model_weights(body.model, manifest)
    assert packed.dtype == np.float32
    assert packed.shape == (manifest.total_params,)

    target_body = NumericMLPBody(
        body_id="codec_test_mlp_target",
        input_dim=3,
        hidden_dims=(16, 12),
        latent_dim=8,
        output_dim=3,
        init_seed=99,
    )
    unpack_model_weights(target_body.model, packed, manifest)
    for (n1, p1), (n2, p2) in zip(
        body.model.named_parameters(), target_body.model.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Parameter {n1} not bit-identical after pack/unpack"

    # Arbitrary custom nn.Module with Conv1d + Linear + frozen param + buffer.
    class _ArbitraryNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(2, 4, kernel_size=3)
            self.fc = nn.Linear(4, 2)
            self.frozen_weight = nn.Parameter(torch.ones(3), requires_grad=False)
            self.register_buffer("running_stat", torch.tensor([1.0, 2.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.conv(x).mean(dim=-1))

    torch.manual_seed(123)
    src_net = _ArbitraryNet()
    dst_net = _ArbitraryNet()
    arb_manifest = build_weight_manifest(src_net)
    assert "frozen_weight" not in arb_manifest.param_names
    assert "running_stat" not in arb_manifest.param_names

    vec = pack_model_weights(src_net, arb_manifest)
    unpack_model_weights(dst_net, vec, arb_manifest)
    for name in arb_manifest.param_names:
        assert torch.equal(
            dict(src_net.named_parameters())[name],
            dict(dst_net.named_parameters())[name],
        )


@pytest.mark.parametrize("use_probe_inputs", [False, True])
def test_canonical_mlp_neuron_alignment_recovers_permutation_and_preserves_function(
    use_probe_inputs: bool,
) -> None:
    """Aligning a randomly neuron-permuted NumericMLPBody preserves outputs (<1e-5) and collapses L2 distance."""
    chain = ("layer_1", "layer_2", "latent", "head")
    ref_body = NumericMLPBody(
        body_id="align_ref",
        input_dim=3,
        hidden_dims=(24, 20),
        latent_dim=12,
        output_dim=3,
        init_seed=17,
    )
    tgt_body = NumericMLPBody(
        body_id="align_tgt",
        input_dim=3,
        hidden_dims=(24, 20),
        latent_dim=12,
        output_dim=3,
        init_seed=17,
    )
    tgt_body.model.load_state_dict(ref_body.model.state_dict(), strict=True)

    rng = np.random.default_rng(2026 if not use_probe_inputs else 2027)
    _permute_mlp_hidden_layers(tgt_body.model, chain, rng)

    manifest = build_weight_manifest(ref_body.model)
    w_ref = pack_model_weights(ref_body.model, manifest)
    w_before = pack_model_weights(tgt_body.model, manifest)
    dist_before = float(np.linalg.norm(w_before - w_ref))
    assert dist_before > 1.0, "Permuted model should start far from reference in weight space"

    torch.manual_seed(55)
    x_eval = torch.randn(64, 3, dtype=torch.float32)
    with torch.no_grad():
        y_before = tgt_body.model(x_eval).clone()

    probe = x_eval if use_probe_inputs else None
    aligned_sd = align_mlp_state_dict_to_reference(
        tgt_body.model,
        ref_body.model,
        chain,
        probe_inputs=probe,
        max_iters=15,
    )
    tgt_body.model.load_state_dict(aligned_sd, strict=True)

    with torch.no_grad():
        y_after = tgt_body.model(x_eval)

    max_out_diff = float(torch.max(torch.abs(y_after - y_before)).item())
    assert max_out_diff < 1e-5, f"Function invariance violated: max_diff={max_out_diff}"

    w_after = pack_model_weights(tgt_body.model, manifest)
    dist_after = float(np.linalg.norm(w_after - w_ref))
    assert dist_after < 1e-5, (
        f"Exact permutation should recover reference weights (dist_before={dist_before:.4f}, "
        f"dist_after={dist_after:.6f})"
    )


# ---------------------------------------------------------------------------
# 4. Conditional Weight Diffusion 2-Mode Synthetic Benchmark (R7C1-3 / R7C1-5 #4)
# ---------------------------------------------------------------------------


def _build_two_mode_benchmark_data() -> dict[str, Any]:
    """Train multi-seed NumericMLPBodies on two distinct synthetic tasks + distinct GhostGraphs."""
    rng = np.random.default_rng(42)
    n_train = 240
    n_val = 120
    x_train = rng.uniform(-1.5, 1.5, size=(n_train, 3)).astype(np.float32)
    x_val = rng.uniform(-1.5, 1.5, size=(n_val, 3)).astype(np.float32)

    def _task_a(x: np.ndarray) -> np.ndarray:
        raw = np.stack(
            [
                np.sin(1.4 * x[:, 0]) + 0.3 * x[:, 1],
                np.cos(1.2 * x[:, 1]) - 0.4 * x[:, 2],
                0.8 * x[:, 2] + 0.5 * np.sin(x[:, 0]),
            ],
            axis=1,
        )
        return raw.astype(np.float32)

    def _task_b(x: np.ndarray) -> np.ndarray:
        raw = np.stack(
            [
                -np.cos(1.5 * x[:, 0]) - 0.5 * x[:, 2],
                0.7 * (x[:, 1] ** 2) - 0.8 + 0.4 * x[:, 0],
                -0.9 * np.sin(1.3 * x[:, 2]) + 0.4 * x[:, 1],
            ],
            axis=1,
        )
        return raw.astype(np.float32)

    y_a_train_raw = _task_a(x_train)
    y_b_train_raw = _task_b(x_train)
    # Standardize both task targets to zero-mean, unit-std so NumericMLPBody target buffers match.
    a_mean, a_std = y_a_train_raw.mean(axis=0), y_a_train_raw.std(axis=0)
    b_mean, b_std = y_b_train_raw.mean(axis=0), y_b_train_raw.std(axis=0)
    y_a_train = (y_a_train_raw - a_mean) / a_std
    y_a_val = (_task_a(x_val) - a_mean) / a_std
    y_b_train = (y_b_train_raw - b_mean) / b_std
    y_b_val = (_task_b(x_val) - b_mean) / b_std

    train_view = ObservationView(
        view_name="bench_train",
        modality="numeric",
        anchor_ids=np.arange(n_train, dtype=np.int64),
        data=x_train,
    )
    val_view = ObservationView(
        view_name="bench_val",
        modality="numeric",
        anchor_ids=np.arange(n_val, dtype=np.int64),
        data=x_val,
    )

    chain = ("layer_1", "layer_2", "latent", "head")
    probe_tensor = torch.from_numpy(x_train[:64].copy())

    n_per_mode = 10
    bodies_a: list[NumericMLPBody] = []
    bodies_b: list[NumericMLPBody] = []
    graphs_a: list[GhostGraph] = []
    graphs_b: list[GhostGraph] = []

    for i in range(n_per_mode):
        ba = NumericMLPBody(
            body_id=f"mode_a_seed_{i}",
            input_dim=3,
            hidden_dims=(16, 16),
            latent_dim=8,
            output_dim=3,
            init_seed=100 + i,
            default_epochs=100,
            default_batch_size=64,
            default_lr=5e-3,
        )
        ba.fit(train_view, y_a_train, seed=200 + i)
        bodies_a.append(ba)
        graphs_a.append(_make_ring_ghost(n_nodes=28, k_half=2, seed=300 + i))

        bb = NumericMLPBody(
            body_id=f"mode_b_seed_{i}",
            input_dim=3,
            hidden_dims=(16, 16),
            latent_dim=8,
            output_dim=3,
            init_seed=400 + i,
            default_epochs=100,
            default_batch_size=64,
            default_lr=5e-3,
        )
        bb.fit(train_view, y_b_train, seed=500 + i)
        bodies_b.append(bb)
        graphs_b.append(_make_clustered_ghost(n_nodes=28, n_clusters=4, seed=600 + i))

    # Canonically align all mode-A bodies to bodies_a[0], and mode-B bodies to bodies_b[0]
    # (after aligning bodies_b[0] to bodies_a[0] for a shared canonical coordinate frame).
    ref_a = bodies_a[0].model
    for ba in bodies_a[1:]:
        align_mlp_to_reference(ba.model, ref_a, chain, probe_inputs=probe_tensor)

    align_mlp_to_reference(bodies_b[0].model, ref_a, chain, probe_inputs=None, max_iters=15)
    ref_b = bodies_b[0].model
    for bb in bodies_b[1:]:
        align_mlp_to_reference(bb.model, ref_b, chain, probe_inputs=probe_tensor)

    manifest = build_weight_manifest(ref_a)
    weights_a = np.stack([pack_model_weights(b.model, manifest) for b in bodies_a], axis=0)
    weights_b = np.stack([pack_model_weights(b.model, manifest) for b in bodies_b], axis=0)

    return {
        "manifest": manifest,
        "weights": np.concatenate([weights_a, weights_b], axis=0),
        "graphs": graphs_a + graphs_b,
        "val_view": val_view,
        "y_a_val": y_a_val,
        "y_b_val": y_b_val,
        "input_mean": x_train.mean(axis=0),
        "input_std": x_train.std(axis=0),
    }


@pytest.mark.slow
def test_conditional_weight_diffusion_two_mode_causal_generation_novelty_and_persistence(
    tmp_path: Path,
) -> None:
    """End-to-end 2-mode benchmark: causal conditioning, 0-grad generation, novelty, anti-cache, save/load."""
    data = _build_two_mode_benchmark_data()
    manifest: WeightManifest = data["manifest"]
    train_weights: np.ndarray = data["weights"]
    train_graphs: list[GhostGraph] = data["graphs"]
    val_view: ObservationView = data["val_view"]
    y_a_val: np.ndarray = data["y_a_val"]
    y_b_val: np.ndarray = data["y_b_val"]

    cfg = WeightDiffusionConfig(
        latent_dim=18,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=40,
        epochs=500,
        batch_size=10,
        lr=3e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        seed=7,
    )
    diffusion = ConditionalWeightDiffusion(cfg)
    train_result = diffusion.fit(train_weights, train_graphs)

    assert isinstance(train_result, WeightDiffusionTrainResult)
    assert train_result.n_samples == train_weights.shape[0]
    assert train_result.raw_weight_dim == train_weights.shape[1]
    assert train_result.final_loss < train_result.initial_loss * 0.5, (
        f"Expected significant loss drop: init={train_result.initial_loss:.4f}, "
        f"final={train_result.final_loss:.4f}"
    )

    # Anti-shortcut check: NO raw training weight matrix or GhostGraph stored on instance.
    stored = _collect_object_arrays(diffusion)
    for attr_path, obj in stored:
        assert not isinstance(obj, GhostGraph), (
            f"ConditionalWeightDiffusion must not retain GhostGraph at {attr_path}"
        )
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            assert tuple(obj.shape) != tuple(train_weights.shape), (
                f"Suspicious raw training-weight-shaped tensor stored at {attr_path}: {obj.shape}"
            )

    # Fresh unseen test GhostGraphs (different seeds & world_ids from training set).
    test_ghost_a = _make_ring_ghost(n_nodes=28, k_half=2, seed=9001, world_id="unseen_ring_world")
    test_ghost_b = _make_clustered_ghost(
        n_nodes=28, n_clusters=4, seed=9002, world_id="unseen_cluster_world"
    )

    def _eval_flat_weights(flat_w: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
        eval_body = NumericMLPBody(
            body_id="eval_zero_grad",
            input_dim=3,
            hidden_dims=(16, 16),
            latent_dim=8,
            output_dim=3,
            init_seed=999,
        )
        eval_body.model.set_input_stats(data["input_mean"], data["input_std"])  # type: ignore[operator]
        eval_body.model.set_target_stats(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32))  # type: ignore[operator]
        unpack_model_weights(eval_body.model, flat_w, manifest)
        preds = eval_body.predict(val_view)
        return compute_mse(y_true, preds), compute_r2(y_true, preds)

    # Sample with ZERO gradient steps across multiple seeds.
    gen_a_list = [diffusion.sample_weights(test_ghost_a, seed=1000 + s) for s in range(4)]
    gen_b_list = [diffusion.sample_weights(test_ghost_b, seed=2000 + s) for s in range(4)]

    # Random untrained baseline.
    rand_body = NumericMLPBody(
        body_id="random_baseline",
        input_dim=3,
        hidden_dims=(16, 16),
        latent_dim=8,
        output_dim=3,
        init_seed=888,
    )
    rand_w = pack_model_weights(rand_body.model, manifest)

    r2_a_matched = float(np.mean([_eval_flat_weights(w, y_a_val)[1] for w in gen_a_list]))
    r2_a_swapped = float(np.mean([_eval_flat_weights(w, y_a_val)[1] for w in gen_b_list]))
    r2_a_random = _eval_flat_weights(rand_w, y_a_val)[1]

    r2_b_matched = float(np.mean([_eval_flat_weights(w, y_b_val)[1] for w in gen_b_list]))
    r2_b_swapped = float(np.mean([_eval_flat_weights(w, y_b_val)[1] for w in gen_a_list]))
    r2_b_random = _eval_flat_weights(rand_w, y_b_val)[1]

    # Causal conditioning assertions (symmetric for Mode A and Mode B).
    assert r2_a_matched > 0.50, f"Mode A zero-grad generation R2 too low: {r2_a_matched:.4f}"
    assert r2_a_matched > r2_a_swapped + 0.30, (
        f"Mode A must beat swapped Ghost B: matched={r2_a_matched:.4f}, swapped={r2_a_swapped:.4f}"
    )
    assert r2_a_matched > r2_a_random + 0.30, (
        f"Mode A must beat random init: matched={r2_a_matched:.4f}, random={r2_a_random:.4f}"
    )

    assert r2_b_matched > 0.50, f"Mode B zero-grad generation R2 too low: {r2_b_matched:.4f}"
    assert r2_b_matched > r2_b_swapped + 0.30, (
        f"Mode B must beat swapped Ghost A: matched={r2_b_matched:.4f}, swapped={r2_b_swapped:.4f}"
    )
    assert r2_b_matched > r2_b_random + 0.30, (
        f"Mode B must beat random init: matched={r2_b_matched:.4f}, random={r2_b_random:.4f}"
    )

    # Novelty: generated weights are NOT memorised copies of any training vector.
    for w_gen in gen_a_list + gen_b_list:
        min_l2 = float(np.min(np.linalg.norm(train_weights - w_gen[None, :], axis=1)))
        assert min_l2 > 1e-2, f"Generated weight is too close to training copy: min_l2={min_l2}"

    # Diversity across seeds.
    seed_div_a = float(np.linalg.norm(gen_a_list[0] - gen_a_list[1]))
    seed_div_b = float(np.linalg.norm(gen_b_list[0] - gen_b_list[1]))
    assert seed_div_a > 1e-2, f"Different seeds produced identical weights (Mode A): {seed_div_a}"
    assert seed_div_b > 1e-2, f"Different seeds produced identical weights (Mode B): {seed_div_b}"

    # Save / Load round-trip deterministic reproducibility.
    ckpt_path = tmp_path / "m7c1_weight_diffusion.pt"
    diffusion.save(ckpt_path)
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)

    w_orig = diffusion.sample_weights(test_ghost_a, seed=4242)
    w_reloaded = reloaded.sample_weights(test_ghost_a, seed=4242)
    np.testing.assert_allclose(w_reloaded, w_orig, atol=1e-6, rtol=0.0)
