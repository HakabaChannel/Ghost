"""Comprehensive tests for Phase U-3A: FixedBasisLoRATrunk & Weight Diffusion v3."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.types import GhostGraph
from ghost.genesis.canonical_corpus import build_frozen_orthogonal_input_adapter
from ghost.genesis.conditioning import (
    GhostConditionConfig,
    extract_ghost_condition_vector,
    extract_ghost_topology_vector,
    ghost_condition_feature_names,
)
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    CanonicalTransformerBackbone,
    FixedBasisLoRAConfig,
    FixedBasisLoRALinear,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
    SequenceInputAdapter,
    load_lora_trunk_safetensors,
    save_lora_trunk_safetensors,
)
from ghost.genesis.weight_codec import OutputHead
from ghost.genesis.weight_diffusion import (
    ConditionalWeightDiffusion,
    ReflowDistillResult,
    ReflowPairDataset,
    WeightDiffusionConfig,
    _ConditionalVelocityNet,
)
from ghost.runtime.device import RuntimePrecisionConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GENESIS_DIR = _REPO_ROOT / "src" / "ghost" / "genesis"


def _make_synthetic_ghost(
    seed: int,
    *,
    n_nodes: int = 24,
    edge_prob: float = 0.25,
    ring_extra: bool = False,
    weight_scale: float = 1.0,
) -> GhostGraph:
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    # Base ring ensures connectivity.
    for i in range(n_nodes):
        j = (i + 1) % n_nodes
        edges.append((i, j))
        weights.append(float(weight_scale * (0.6 + 0.4 * rng.random())))
        if ring_extra:
            j2 = (i + 2) % n_nodes
            edges.append((i, j2))
            weights.append(float(weight_scale * (0.5 + 0.5 * rng.random())))
    for i in range(n_nodes):
        for j in range(i + 2, n_nodes):
            if i == 0 and j == n_nodes - 1:
                continue
            if rng.random() < edge_prob:
                edges.append((i, j))
                weights.append(float(weight_scale * (0.3 + 0.7 * rng.random())))
    # Symmetrize unique undirected pairs in ascending (u, v) order.
    uniq: dict[tuple[int, int], float] = {}
    for (u, v), w in zip(edges, weights):
        a, b = (u, v) if u < v else (v, u)
        uniq[(a, b)] = w
    adj = np.asarray(sorted(uniq.keys()), dtype=np.int64)
    ew = np.asarray([uniq[(int(u), int(v))] for u, v in adj], dtype=np.float32)
    return GhostGraph(
        world_id=f"synthetic_{seed}",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=adj,
        edge_weights=ew,
        null_baseline_mean=0.10 + 0.01 * (seed % 5),
        null_baseline_std=0.02 + 0.005 * (seed % 3),
        calibrated_alignment_score=0.70 + 0.02 * (seed % 4),
    )


def _permute_ghost(graph: GhostGraph, perm: np.ndarray) -> GhostGraph:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.shape[0], dtype=np.int64)
    new_adj = np.empty_like(graph.adjacency_indices)
    for idx, (u, v) in enumerate(graph.adjacency_indices):
        nu, nv = int(inv[int(u)]), int(inv[int(v)])
        new_adj[idx] = (nu, nv) if nu < nv else (nv, nu)
    order = np.lexsort((new_adj[:, 1], new_adj[:, 0]))
    return GhostGraph(
        world_id=graph.world_id,
        anchor_ids=np.arange(graph.n_anchors, dtype=np.int64),
        source_ids=graph.source_ids,
        adjacency_indices=new_adj[order],
        edge_weights=graph.edge_weights[order].copy(),
        null_baseline_mean=graph.null_baseline_mean,
        null_baseline_std=graph.null_baseline_std,
        calibrated_alignment_score=graph.calibrated_alignment_score,
    )


# ---------------------------------------------------------------------------
# 1. AST Static Checks: zero bare asserts & INV-1 layer isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "lora_trunk.py",
        "weight_diffusion.py",
        "weight_codec.py",
        "conditioning.py",
    ],
)
def test_ast_zero_bare_asserts_and_inv1_isolation(filename: str) -> None:
    path = _GENESIS_DIR / filename
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_lines == [], f"Found bare assert statement(s) in {filename} at lines {assert_lines}"

    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                imported.append(node.module)

    violations = [
        mod
        for mod in imported
        if any(mod == pref or mod.startswith(f"{pref}.") for pref in forbidden_prefixes)
    ]
    assert violations == [], f"INV-1 violation in {filename}: forbidden imports {violations}"


# ---------------------------------------------------------------------------
# 2. FixedBasisLoRATrunk & SequenceInputAdapter Contract Tests
# ---------------------------------------------------------------------------


def test_fixed_basis_lora_linear_orthogonality_freeze_and_grad() -> None:
    torch.manual_seed(7)
    base = nn.Linear(32, 48)
    with pytest.raises(ValueError):
        FixedBasisLoRALinear(base, rank=33, alpha=16.0, basis_seed=0)
    with pytest.raises(ValueError):
        FixedBasisLoRALinear(base, rank=8, alpha=0.0, basis_seed=0)

    layer = FixedBasisLoRALinear(base, rank=8, alpha=16.0, basis_seed=42)
    a_np = layer.lora_A.detach().cpu().numpy()
    gram_err = float(np.max(np.abs((a_np @ a_np.T) - np.eye(8, dtype=np.float32))))
    assert gram_err < 1e-4

    assert not layer.base.weight.requires_grad
    assert layer.base.bias is not None and not layer.base.bias.requires_grad
    assert not layer.lora_A.requires_grad
    assert layer.lora_B.requires_grad

    x = torch.randn(12, 32)
    # Initial lora_B == 0 -> exact identity match with frozen base.
    y_init = layer(x)
    y_base = layer.base(x)
    assert float(torch.max(torch.abs(y_init - y_base)).item()) == 0.0

    base_w_before = layer.base.weight.detach().clone()
    base_b_before = layer.base.bias.detach().clone()
    a_before = layer.lora_A.detach().clone()

    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    loss = ((layer(x) - torch.ones_like(y_init)) ** 2).mean()
    loss.backward()
    assert layer.base.weight.grad is None
    assert layer.base.bias.grad is None
    assert layer.lora_A.grad is None
    assert layer.lora_B.grad is not None
    assert float(torch.linalg.norm(layer.lora_B.grad).item()) > 0.0
    opt.step()

    assert float(torch.max(torch.abs(layer.base.weight - base_w_before)).item()) == 0.0
    assert float(torch.max(torch.abs(layer.base.bias - base_b_before)).item()) == 0.0
    assert float(torch.max(torch.abs(layer.lora_A - a_before)).item()) == 0.0
    assert float(torch.linalg.norm(layer.lora_B).item()) > 0.0


def test_fixed_basis_lora_trunk_shapes_loops_pack_unpack_and_safetensors(tmp_path: Path) -> None:
    bb_cfg = CanonicalBackboneConfig(
        d_model=64,
        nhead=4,
        dim_feedforward=192,
        n_blocks=3,
        latent_dim=32,
        n_loops=2,
        activation="gelu",
    )
    lora_cfg = FixedBasisLoRAConfig(
        backbone_config=bb_cfg,
        rank=8,
        alpha=16.0,
        backbone_seed=11,
        basis_seed=101,
    )
    trunk = FixedBasisLoRATrunk(lora_cfg)

    # Verify all lora_A buffers are orthonormal.
    for name, mod in trunk.named_modules():
        if isinstance(mod, FixedBasisLoRALinear):
            a_np = mod.lora_A.detach().cpu().numpy()
            err = float(np.max(np.abs((a_np @ a_np.T) - np.eye(mod.rank, dtype=np.float32))))
            assert err < 1e-4, f"{name} lora_A orthogonality error={err}"

    # Verify both 2D (B, d_model) and 3D (B, L, d_model) forward + looped features.
    x_2d = torch.randn(5, 64)
    z_2d, feats_2d = trunk.forward_with_features(x_2d)
    assert z_2d.shape == (5, 32)
    assert "latent" in feats_2d
    for step in range(1, bb_cfg.n_blocks * bb_cfg.n_loops + 1):
        assert f"depth_step_{step}" in feats_2d
        assert feats_2d[f"depth_step_{step}"].shape == (5, 64)

    x_3d = torch.randn(5, 7, 64)
    z_3d, feats_3d = trunk.forward_with_features(x_3d)
    assert z_3d.shape == (5, 32)
    assert feats_3d["depth_step_6"].shape == (5, 64)

    # Train 1 step and confirm frozen params remain bit-identical.
    frozen_before = {
        k: p.detach().clone() for k, p in trunk.named_parameters() if not p.requires_grad
    }
    buffers_before = {k: b.detach().clone() for k, b in trunk.named_buffers()}
    fp_before = trunk.backbone_fingerprint_sha256()

    opt = torch.optim.AdamW([p for p in trunk.parameters() if p.requires_grad], lr=1e-2)
    loss = (trunk(x_3d) ** 2).mean()
    loss.backward()
    for name, p in trunk.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param {name} received gradient!"
    opt.step()

    for k, old_t in frozen_before.items():
        cur_t = dict(trunk.named_parameters())[k]
        assert float(torch.max(torch.abs(cur_t - old_t)).item()) == 0.0
    for k, old_b in buffers_before.items():
        cur_b = dict(trunk.named_buffers())[k]
        assert float(torch.max(torch.abs(cur_b - old_b)).item()) == 0.0
    assert trunk.backbone_fingerprint_sha256() == fp_before

    # pack / unpack roundtrip exactness.
    packed = trunk.pack_weights()
    slices = trunk.layer_group_slices()
    assert slices[0][0] == 0 and slices[-1][1] == packed.shape[0]
    trunk2 = FixedBasisLoRATrunk(lora_cfg)
    trunk2.unpack_weights(packed)
    assert float(np.max(np.abs(trunk2.pack_weights() - packed))) == 0.0
    assert float(torch.max(torch.abs(trunk2(x_3d) - trunk(x_3d))).item()) == 0.0

    # safetensors save / load roundtrip exactness.
    ckpt_path = tmp_path / "lora_trunk.safetensors"
    save_lora_trunk_safetensors(ckpt_path, trunk, metadata={"tag": "u3a_test"})
    loaded_trunk, meta = load_lora_trunk_safetensors(ckpt_path)
    assert meta == {"tag": "u3a_test"}
    assert float(np.max(np.abs(loaded_trunk.pack_weights() - packed))) == 0.0
    assert float(torch.max(torch.abs(loaded_trunk(x_3d) - trunk(x_3d))).item()) == 0.0

    # Tampering backbone_fingerprint_sha256 must raise ValueError.
    tampered_path = tmp_path / "lora_trunk_tampered.safetensors"
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as h:
        tampered_meta = dict(h.metadata())
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    orig_fp = tampered_meta["backbone_fingerprint_sha256"]
    tampered_meta["backbone_fingerprint_sha256"] = ("0" if orig_fp[0] != "0" else "1") + orig_fp[1:]
    safetensors_save_file(tensors, str(tampered_path), metadata=tampered_meta)
    with pytest.raises(ValueError, match="fingerprint"):
        load_lora_trunk_safetensors(tampered_path)


def test_sequence_input_adapter_and_lora_trunk_model() -> None:
    seq_adapter = SequenceInputAdapter(vocab_size=59, d_model=64, max_seq_len=20, seed=5)
    assert sum(p.numel() for p in seq_adapter.parameters()) == 0
    e_np = seq_adapter.token_table.detach().cpu().numpy()
    gram_err = float(np.max(np.abs((e_np @ e_np.T) - np.eye(59, dtype=np.float32))))
    assert gram_err < 1e-4

    tokens = torch.randint(0, 59, (6, 4), dtype=torch.long)
    out = seq_adapter(tokens)
    assert out.shape == (6, 4, 64)
    assert bool(torch.all(torch.isfinite(out)).item())

    with pytest.raises(ValueError):
        SequenceInputAdapter(vocab_size=65, d_model=64, max_seq_len=10)

    trunk = FixedBasisLoRATrunk(FixedBasisLoRAConfig(rank=8))
    head = OutputHead(latent_dim=32, output_dim=59, task_type="classification")
    model = LoRATrunkModel(seq_adapter, trunk, head)
    logits, feats = model.forward_with_features(tokens)
    assert logits.shape == (6, 59)
    assert "adapter" in feats and "latent" in feats

    # Vector InputAdapter compatibility as well.
    vec_adapter = build_frozen_orthogonal_input_adapter(3, 64, seed=9)
    reg_head = OutputHead(latent_dim=32, output_dim=3, task_type="regression")
    vec_model = LoRATrunkModel(vec_adapter, trunk, reg_head)
    preds = vec_model(torch.randn(4, 3))
    assert preds.shape == (4, 3)


# ---------------------------------------------------------------------------
# 3. Geodesic Conditioning Tests
# ---------------------------------------------------------------------------


def test_conditioning_geodesic_flag_permutation_invariance_and_compat() -> None:
    g = _make_synthetic_ghost(3, n_nodes=20, edge_prob=0.2)
    cfg_default = GhostConditionConfig()
    assert cfg_default.include_geodesic_features is False
    v_default = extract_ghost_condition_vector(g, cfg_default)
    assert v_default.shape[0] == len(ghost_condition_feature_names(cfg_default))

    cfg_geo = GhostConditionConfig(include_geodesic_features=True)
    v_geo = extract_ghost_condition_vector(g, cfg_geo)
    names_geo = ghost_condition_feature_names(cfg_geo)
    assert v_geo.shape[0] == len(names_geo) == v_default.shape[0] + 15
    assert bool(np.all(np.isfinite(v_geo)))

    topo_geo = extract_ghost_topology_vector(g, cfg_geo, include_edge_weights=False)
    assert topo_geo.shape[0] == len(
        ghost_condition_feature_names(cfg_geo, include_calibration=False, include_edge_weights=False)
    )

    # Node permutation invariance.
    rng = np.random.default_rng(123)
    perm = rng.permutation(g.n_anchors)
    g_perm = _permute_ghost(g, perm)
    v_geo_perm = extract_ghost_condition_vector(g_perm, cfg_geo)
    assert float(np.max(np.abs(v_geo - v_geo_perm))) < 1e-5

    # Backward compatibility when key is absent in legacy dict.
    legacy_dict = {
        "n_eigs": 8,
        "include_lcc_spectrum": True,
        "eps": 1e-6,
        "include_all_nonzero_spectrum": True,
        "include_multicomponent_topology": True,
        "include_anchor_relative_features": True,
    }
    loaded_cfg = GhostConditionConfig.from_dict(legacy_dict)
    assert loaded_cfg.include_geodesic_features is False


# ---------------------------------------------------------------------------
# 4. ConditionalWeightDiffusion U-3 Tests: Scale Asymmetry, Auto-SVD, OFAT, P-5, Reflow, v2/v3
# ---------------------------------------------------------------------------


def test_norm_decoupled_group_asymmetric_scale_and_sparse_zeros() -> None:
    rng = np.random.default_rng(42)
    n_a, n_b = 10, 10
    dim = 120
    layer_groups = ((0, 40), (40, 80), (80, 120))

    # Build Domain A (L2 ~ 10.0) and Domain B (L2 ~ 35.0) with 50% WD-pruned exact zeros.
    mask = np.zeros(dim, dtype=np.float64)
    mask[::2] = 1.0  # 50% exact zeros across every group.

    def _make_domain_weights(n: int, target_l2: float, base_seed: int) -> np.ndarray:
        r = np.random.default_rng(base_seed)
        proto = r.standard_normal(dim) * mask
        rows = []
        for _ in range(n):
            v = (proto + 0.15 * r.standard_normal(dim)) * mask
            v = v * (target_l2 / max(float(np.linalg.norm(v)), 1e-12))
            rows.append(v)
        return np.stack(rows, axis=0).astype(np.float32)

    w_a = _make_domain_weights(n_a, 10.0, 100)
    w_b = _make_domain_weights(n_b, 35.0, 200)
    w_all = np.concatenate([w_a, w_b], axis=0)
    graphs = [_make_synthetic_ghost(i, edge_prob=0.2 if i < n_a else 0.45) for i in range(n_a + n_b)]

    # Verify direction RMS alignment to 1.0 +/- 1e-5 for every sample & group.
    eps = 1e-6
    for start, stop in layer_groups:
        block = w_all[:, start:stop].astype(np.float64)
        s_g = np.sqrt(np.mean(block * block, axis=1) + eps * eps)
        w_dir_g = block / s_g[:, None]
        rms_g = np.sqrt(np.mean(w_dir_g * w_dir_g, axis=1))
        assert float(np.max(np.abs(rms_g - 1.0))) < 1e-5

    cfg = WeightDiffusionConfig(
        normalization_mode="norm_decoupled_group",
        svd_variance_threshold=0.99,
        max_latent_dim=19,
        epochs=15,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=8,
        seed=0,
    )
    wd = ConditionalWeightDiffusion(cfg)
    wd.fit(w_all, graphs, layer_groups=layer_groups)

    rec = wd.reconstruct_weights(w_all)
    rec_norms_a = np.linalg.norm(rec[:n_a], axis=1)
    rec_norms_b = np.linalg.norm(rec[n_a:], axis=1)
    assert abs(float(np.mean(rec_norms_a)) - 10.0) < 0.25
    assert abs(float(np.mean(rec_norms_b)) - 35.0) < 0.75


def test_auto_rank_svd_exceeds_16_and_v3_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_samples = 30
    raw_dim = 96
    # Construct rank-24 synthetic data with equal singular values so 95% variance requires d >= 23 > 16.
    q_left, _ = np.linalg.qr(rng.standard_normal((n_samples, 24)))
    q_right, _ = np.linalg.qr(rng.standard_normal((raw_dim, 24)))
    w_all = (q_left @ np.diag(np.linspace(1.2, 0.8, 24)) @ q_right.T).astype(np.float32)
    graphs = [_make_synthetic_ghost(i + 10, edge_prob=0.15 + 0.01 * i) for i in range(n_samples)]
    layer_groups = ((0, 32), (32, 64), (64, 96))

    cfg = WeightDiffusionConfig.u3_preset(
        svd_variance_threshold=0.95,
        max_latent_dim=28,
        epochs=12,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=6,
        seed=3,
    )
    wd = ConditionalWeightDiffusion(cfg)
    res = wd.fit(
        w_all,
        graphs,
        layer_groups=layer_groups,
        runtime_config=RuntimePrecisionConfig(device="cpu", use_bf16=False),
    )
    assert wd.dir_latent_dim > 16
    assert wd.latent_dim == wd.dir_latent_dim + len(layer_groups)
    assert res.explained_variance_ratio >= 0.95

    ckpt = tmp_path / "wd_v3.safetensors"
    wd.save(ckpt)
    with safe_open(str(ckpt), framework="pt", device="cpu") as h:
        assert h.metadata()["format"] == "ghost_conditional_weight_diffusion_safetensors_v3"

    loaded = ConditionalWeightDiffusion.load(ckpt)
    assert loaded.dir_latent_dim == wd.dir_latent_dim
    assert loaded.latent_dim == wd.latent_dim
    assert loaded.layer_groups == layer_groups

    s_orig = wd.sample_weights(graphs[0], seed=19, steps=6)
    s_load = loaded.sample_weights(graphs[0], seed=19, steps=6)
    assert float(np.max(np.abs(s_orig - s_load))) == 0.0


def test_ofat_wiring_all_u3_switches() -> None:
    rng = np.random.default_rng(11)
    n_samples = 14
    raw_dim = 48
    layer_groups = ((0, 16), (16, 32), (32, 48))
    w_all = rng.standard_normal((n_samples, raw_dim)).astype(np.float32)
    w_all[:7] *= 1.0
    w_all[7:] *= 4.0
    graphs = [_make_synthetic_ghost(i + 50, edge_prob=0.18 + 0.02 * i) for i in range(n_samples)]
    probe_g = graphs[0]

    base_kwargs = dict(
        latent_dim=6,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=8,
        epochs=20,
        batch_size=7,
        cfg_dropout=0.2,
        guidance_scale=2.0,
        seed=5,
    )

    def _fit_and_sample(cfg: WeightDiffusionConfig) -> np.ndarray:
        model = ConditionalWeightDiffusion(cfg)
        model.fit(w_all, graphs, layer_groups=layer_groups)
        return model.sample_weights(probe_g, seed=123)

    w_base = _fit_and_sample(WeightDiffusionConfig(**base_kwargs))

    # OFAT 1: normalization_mode = layer_group_rms
    w_lgr = _fit_and_sample(
        WeightDiffusionConfig(**base_kwargs, normalization_mode="layer_group_rms")
    )
    assert float(np.max(np.abs(w_lgr - w_base))) > 1e-4

    # OFAT 2: normalization_mode = norm_decoupled_group
    w_ndg = _fit_and_sample(
        WeightDiffusionConfig(**base_kwargs, normalization_mode="norm_decoupled_group")
    )
    assert float(np.max(np.abs(w_ndg - w_base))) > 1e-4
    assert float(np.max(np.abs(w_ndg - w_lgr))) > 1e-4

    # OFAT 3: cfg_delta_norm_clip (using tight clip so clamping definitely activates)
    w_cfg_clip = _fit_and_sample(
        WeightDiffusionConfig(**base_kwargs, cfg_delta_norm_clip=0.05)
    )
    assert float(np.max(np.abs(w_cfg_clip - w_base))) > 1e-5

    # OFAT 4: cond_norm_mode = block
    w_block = _fit_and_sample(WeightDiffusionConfig(**base_kwargs, cond_norm_mode="block"))
    assert float(np.max(np.abs(w_block - w_base))) > 1e-4

    # OFAT 5: svd_variance_threshold
    w_auto = _fit_and_sample(
        WeightDiffusionConfig(**base_kwargs, svd_variance_threshold=0.95, max_latent_dim=13)
    )
    assert float(np.max(np.abs(w_auto - w_base))) > 1e-4

    # OFAT 6: include_geodesic_features
    w_geo = _fit_and_sample(
        WeightDiffusionConfig(
            **base_kwargs,
            condition_config=GhostConditionConfig(include_geodesic_features=True),
        )
    )
    assert float(np.max(np.abs(w_geo - w_base))) > 1e-4


def test_extreme_scale_stability_p5_block_norm_and_clamped_cfg() -> None:
    torch.manual_seed(0)
    net = _ConditionalVelocityNet(
        latent_dim=12,
        cond_dim=90,
        hidden_dim=64,
        n_blocks=2,
        cond_norm_mode="block",
    )
    net.eval()
    z = torch.randn(4, 12)
    t = torch.linspace(0.0, 1.0, 4)
    for scale in (1e4, -1e4):
        extreme_cond = torch.full((4, 90), scale, dtype=torch.float32)
        with torch.no_grad():
            out = net(z, t, extreme_cond)
        assert bool(torch.all(torch.isfinite(out)).item())
        assert float(torch.max(torch.abs(out)).item()) < 1e3

    # End-to-end sample_weights stability under +/-1e4 extreme condition vector.
    rng = np.random.default_rng(19)
    w_all = rng.standard_normal((10, 32)).astype(np.float32)
    graphs = [_make_synthetic_ghost(i + 1, edge_prob=0.25) for i in range(10)]
    cfg = WeightDiffusionConfig.u3_preset(
        epochs=15,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=8,
        cfg_delta_norm_clip=2.0,
        cfg_velocity_norm_clip=10.0,
        seed=2,
    )
    wd = ConditionalWeightDiffusion(cfg)
    wd.fit(w_all, graphs, layer_groups=((0, 16), (16, 32)))

    # Extreme OOD graph whose standardized features explode (e.g. giant edge weights / score).
    base_g = graphs[0]
    extreme_g = GhostGraph(
        world_id="extreme_ood",
        anchor_ids=base_g.anchor_ids,
        source_ids=base_g.source_ids,
        adjacency_indices=base_g.adjacency_indices,
        edge_weights=np.full_like(base_g.edge_weights, 1e4),
        null_baseline_mean=1e4,
        null_baseline_std=1e4,
        calibrated_alignment_score=-1e4,
    )
    sampled = wd.sample_weights(extreme_g, seed=7)
    assert sampled.shape == (32,)
    assert bool(np.all(np.isfinite(sampled)))
    assert float(np.linalg.norm(sampled)) < 1e4


def test_reflow_distillation_1_and_4_step_zero_grad_and_v3_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    w_all = rng.standard_normal((12, 36)).astype(np.float32)
    graphs = [_make_synthetic_ghost(i + 80, edge_prob=0.22 + 0.02 * i) for i in range(12)]
    layer_groups = ((0, 18), (18, 36))

    cfg = WeightDiffusionConfig.u3_preset(
        epochs=20,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=16,
        seed=4,
    )
    teacher = ConditionalWeightDiffusion(cfg)
    teacher.fit(w_all, graphs, layer_groups=layer_groups)

    pairs = teacher.generate_reflow_pairs(graphs[:6], n_pairs_per_graph=3, seed=10)
    assert isinstance(pairs, ReflowPairDataset)
    assert pairs.n_pairs == 18
    assert pairs.z0.shape == (18, teacher.latent_dim)
    assert pairs.z1.shape == (18, teacher.latent_dim)

    student, distill_res = teacher.distill_reflow(
        pairs,
        epochs=25,
        student_steps=4,
        seed=21,
        runtime_config=RuntimePrecisionConfig(device="cpu", use_bf16=False),
    )
    assert isinstance(distill_res, ReflowDistillResult)
    assert student.reflow_generation == 1
    assert distill_res.student_steps == 4
    assert distill_res.final_loss < distill_res.initial_loss

    # Verify 4-step and 1-step sampling: zero-grad, finite, deterministic seed reproducibility.
    assert student._net is not None
    for p in student._net.parameters():
        p.grad = None
    w_4a = student.sample_weights(graphs[0], seed=99, steps=4)
    w_4b = student.sample_weights(graphs[0], seed=99, steps=4)
    w_1a = student.sample_weights(graphs[0], seed=99, steps=1)
    w_1b = student.sample_weights(graphs[0], seed=99, steps=1)
    for p in student._net.parameters():
        assert p.grad is None

    assert bool(np.all(np.isfinite(w_4a))) and bool(np.all(np.isfinite(w_1a)))
    assert float(np.max(np.abs(w_4a - w_4b))) == 0.0
    assert float(np.max(np.abs(w_1a - w_1b))) == 0.0

    # Save & load student v3 checkpoint with exact roundtrip.
    student_ckpt = tmp_path / "student_reflow_v3.safetensors"
    student.save(student_ckpt)
    with safe_open(str(student_ckpt), framework="pt", device="cpu") as h:
        meta = h.metadata()
        assert meta["format"] == "ghost_conditional_weight_diffusion_safetensors_v3"
        assert meta["reflow_generation"] == "1"

    reloaded = ConditionalWeightDiffusion.load(student_ckpt)
    assert reloaded.reflow_generation == 1
    w_4_reload = reloaded.sample_weights(graphs[0], seed=99, steps=4)
    assert float(np.max(np.abs(w_4_reload - w_4a))) == 0.0


def test_v2_checkpoint_backward_compatibility(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    w_all = rng.standard_normal((10, 24)).astype(np.float32)
    graphs = [_make_synthetic_ghost(i + 200, edge_prob=0.25) for i in range(10)]

    legacy_cfg = WeightDiffusionConfig(
        latent_dim=6,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=8,
        epochs=15,
        seed=8,
    )
    wd = ConditionalWeightDiffusion(legacy_cfg)
    wd.fit(w_all, graphs)

    ckpt_v2 = tmp_path / "legacy_v2.safetensors"
    wd.save(ckpt_v2)

    with safe_open(str(ckpt_v2), framework="pt", device="cpu") as h:
        raw_meta = dict(h.metadata())
        assert raw_meta["format"] == "ghost_conditional_weight_diffusion_safetensors_v2"
        # Simulate an authentic pre-U3 v2 file whose config_json & conditioner_json lack all U-3 keys.
        cfg_dict = json.loads(raw_meta["config_json"])
        for u3_key in (
            "normalization_mode",
            "norm_eps",
            "scale_latent_weight",
            "renormalize_decoded_direction",
            "log_scale_clip_margin",
            "svd_variance_threshold",
            "min_latent_dim",
            "max_latent_dim",
            "cond_norm_mode",
            "cfg_delta_norm_clip",
            "cfg_velocity_norm_clip",
        ):
            cfg_dict.pop(u3_key, None)
        cfg_dict["condition_config"].pop("include_geodesic_features", None)
        cond_dict = json.loads(raw_meta["conditioner_json"])
        cond_dict["config"].pop("include_geodesic_features", None)
        raw_meta["config_json"] = json.dumps(cfg_dict, sort_keys=True)
        raw_meta["conditioner_json"] = json.dumps(cond_dict, sort_keys=True)
        tensors = {k: h.get_tensor(k) for k in h.keys()}

    stripped_v2 = tmp_path / "pre_u3_v2.safetensors"
    safetensors_save_file(tensors, str(stripped_v2), metadata=raw_meta)

    loaded = ConditionalWeightDiffusion.load(stripped_v2)
    s_orig = wd.sample_weights(graphs[0], seed=42)
    s_load = loaded.sample_weights(graphs[0], seed=42)
    assert float(np.max(np.abs(s_orig - s_load))) == 0.0


# ---------------------------------------------------------------------------
# 5. Phase U-3A.2: CanonicalBackboneConfig.base_init_scale Validation, OFAT & Roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_scale",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_canonical_backbone_config_base_init_scale_validation(bad_scale: object) -> None:
    with pytest.raises(ValueError, match="base_init_scale"):
        CanonicalBackboneConfig(base_init_scale=bad_scale)  # type: ignore[arg-type]


def test_canonical_backbone_config_base_init_scale_backward_compat() -> None:
    default_cfg = CanonicalBackboneConfig()
    assert default_cfg.base_init_scale == 1.0
    d_default = default_cfg.to_dict()
    expected_legacy_keys = {
        "d_model",
        "nhead",
        "dim_feedforward",
        "n_blocks",
        "latent_dim",
        "n_loops",
        "activation",
    }
    assert set(d_default.keys()) == expected_legacy_keys

    restored_legacy = CanonicalBackboneConfig.from_dict(d_default)
    assert restored_legacy == default_cfg
    assert restored_legacy.base_init_scale == 1.0

    scaled_cfg = CanonicalBackboneConfig(base_init_scale=0.25)
    d_scaled = scaled_cfg.to_dict()
    assert "base_init_scale" in d_scaled
    assert d_scaled["base_init_scale"] == 0.25
    assert CanonicalBackboneConfig.from_json(scaled_cfg.to_json()) == scaled_cfg


def test_base_init_scale_ofat_fingerprint_forward_and_gradients() -> None:
    cfg_full = FixedBasisLoRAConfig(
        backbone_config=CanonicalBackboneConfig(base_init_scale=1.0),
        rank=8,
        alpha=16.0,
        backbone_seed=11,
        basis_seed=101,
    )
    cfg_scaled = FixedBasisLoRAConfig(
        backbone_config=CanonicalBackboneConfig(base_init_scale=0.25),
        rank=8,
        alpha=16.0,
        backbone_seed=11,
        basis_seed=101,
    )

    trunk_full = FixedBasisLoRATrunk(cfg_full)
    trunk_scaled = FixedBasisLoRATrunk(cfg_scaled)

    # Backbone fingerprints must differ when base_init_scale changes.
    assert trunk_full.backbone_fingerprint_sha256() != trunk_scaled.backbone_fingerprint_sha256()

    # Verify Linear base weights/biases are scaled by 0.25 while LayerNorm affine params are untouched.
    params_full = dict(trunk_full.named_parameters())
    params_scaled = dict(trunk_scaled.named_parameters())
    for name, p_full in params_full.items():
        p_scaled = params_scaled[name]
        if not p_full.requires_grad:
            if ".base.weight" in name or ".base.bias" in name:
                assert float(torch.max(torch.abs(p_scaled - 0.25 * p_full)).item()) < 1e-6
            else:
                # LayerNorm weights & biases remain untouched.
                assert float(torch.max(torch.abs(p_scaled - p_full)).item()) == 0.0

    # Initial forward outputs must differ significantly.
    torch.manual_seed(77)
    x = torch.randn(6, 5, 64)
    y_full = trunk_full(x)
    y_scaled = trunk_scaled(x)
    assert float(torch.max(torch.abs(y_full - y_scaled)).item()) > 1e-3

    # Step-1 gradients on all lora_B layers must differ, be finite, and be strictly non-zero.
    target = torch.zeros_like(y_full)
    loss_full = ((y_full - target) ** 2).mean()
    loss_scaled = ((y_scaled - target) ** 2).mean()
    loss_full.backward()
    loss_scaled.backward()

    mods_full = dict(trunk_full.named_modules())
    mods_scaled = dict(trunk_scaled.named_modules())
    n_lora_layers = 0
    for lname in trunk_full.lora_layer_names:
        m_full = mods_full[lname]
        m_scaled = mods_scaled[lname]
        assert isinstance(m_full, FixedBasisLoRALinear)
        assert isinstance(m_scaled, FixedBasisLoRALinear)
        g_full = m_full.lora_B.grad
        g_scaled = m_scaled.lora_B.grad
        assert g_full is not None and g_scaled is not None
        assert bool(torch.all(torch.isfinite(g_full)).item())
        assert bool(torch.all(torch.isfinite(g_scaled)).item())
        assert float(torch.linalg.norm(g_full).item()) > 0.0
        assert float(torch.linalg.norm(g_scaled).item()) > 0.0
        assert float(torch.max(torch.abs(g_full - g_scaled)).item()) > 1e-5
        n_lora_layers += 1
    assert n_lora_layers == 13


def test_base_init_scale_safetensors_exact_roundtrip(tmp_path: Path) -> None:
    cfg = FixedBasisLoRAConfig(
        backbone_config=CanonicalBackboneConfig(base_init_scale=0.25),
        rank=16,
        alpha=32.0,
        backbone_seed=19,
        basis_seed=107,
    )
    trunk = FixedBasisLoRATrunk(cfg)
    torch.manual_seed(99)
    x = torch.randn(4, 3, 64)
    opt = torch.optim.AdamW([p for p in trunk.parameters() if p.requires_grad], lr=5e-3)
    loss = ((trunk(x) - 0.5) ** 2).mean()
    loss.backward()
    opt.step()

    packed = trunk.pack_weights()
    ckpt_path = tmp_path / "lora_scaled_025.safetensors"
    save_lora_trunk_safetensors(ckpt_path, trunk, metadata={"scale": 0.25})
    loaded_trunk, meta = load_lora_trunk_safetensors(ckpt_path)

    assert meta == {"scale": 0.25}
    assert loaded_trunk.config.backbone_config.base_init_scale == 0.25
    assert loaded_trunk.backbone_fingerprint_sha256() == trunk.backbone_fingerprint_sha256()
    assert float(np.max(np.abs(loaded_trunk.pack_weights() - packed))) == 0.0
    assert float(torch.max(torch.abs(loaded_trunk(x) - trunk(x))).item()) == 0.0


def test_clamped_cfg_high_dim_rms_continuity_and_no_v_cond_degradation() -> None:
    """Verify CFG clamping is continuous at w=1.0, RMS-scaled in d=68, and exact at w=0.0."""

    class _ConstantVelocityStub(torch.nn.Module):
        def __init__(self, v_cond_vec: torch.Tensor, v_uncond_vec: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("v_cond_vec", v_cond_vec.clone())
            self.register_buffer("v_uncond_vec", v_uncond_vec.clone())

        def forward(
            self,
            z: torch.Tensor,
            t: torch.Tensor,
            cond: torch.Tensor,
        ) -> torch.Tensor:
            del z, t
            is_uncond = torch.all(cond == 0.0, dim=-1, keepdim=True)
            vc = self.v_cond_vec.unsqueeze(0).expand(cond.shape[0], -1)
            vu = self.v_uncond_vec.unsqueeze(0).expand(cond.shape[0], -1)
            return torch.where(is_uncond, vu, vc)

    d_latent = 68
    z0 = torch.zeros((2, d_latent), dtype=torch.float32)
    cond = torch.ones((2, 8), dtype=torch.float32)

    # Case 1: In-domain high-dim delta has per-coord RMS = 1.0 (L2 = sqrt(68) ~ 8.25 > 3.0).
    # With cfg_delta_norm_clip=3.0 (RMS), normal guidance must pass through unattenuated.
    v_uncond = torch.full((d_latent,), 0.25, dtype=torch.float32)
    v_cond = torch.full((d_latent,), 1.25, dtype=torch.float32)  # delta = 1.0 everywhere => RMS=1.0

    wd_clipped = ConditionalWeightDiffusion(
        WeightDiffusionConfig(cfg_dropout=0.15, guidance_scale=1.2, cfg_delta_norm_clip=3.0)
    )
    wd_clipped._net = _ConstantVelocityStub(v_cond, v_uncond)  # type: ignore[assignment]

    wd_unclipped = ConditionalWeightDiffusion(
        WeightDiffusionConfig(cfg_dropout=0.15, guidance_scale=1.2, cfg_delta_norm_clip=None)
    )
    wd_unclipped._net = _ConstantVelocityStub(v_cond, v_uncond)  # type: ignore[assignment]

    z_clip = wd_clipped._integrate_ode(z0, cond, steps=4, guidance_scale=1.2)
    z_unclip = wd_unclipped._integrate_ode(z0, cond, steps=4, guidance_scale=1.2)
    assert float(torch.max(torch.abs(z_clip - z_unclip)).item()) < 1e-6

    # Case 2: Continuity at w = 1.0 even under a very tight clip (0.1 < RMS=1.0).
    wd_tight = ConditionalWeightDiffusion(
        WeightDiffusionConfig(cfg_dropout=0.15, guidance_scale=1.2, cfg_delta_norm_clip=0.1)
    )
    wd_tight._net = _ConstantVelocityStub(v_cond, v_uncond)  # type: ignore[assignment]
    z_w1 = wd_tight._integrate_ode(z0, cond, steps=4, guidance_scale=1.0)
    z_w1_eps = wd_tight._integrate_ode(z0, cond, steps=4, guidance_scale=1.0 + 1e-4)
    assert float(torch.max(torch.abs(z_w1 - v_cond.unsqueeze(0))).item()) < 1e-6
    assert float(torch.max(torch.abs(z_w1_eps - z_w1)).item()) < 1e-4

    # Case 3: True OOD overshoot (RMS=10.0 > clip=3.0) clamps ONLY (w - 1) * delta, preserving v_cond.
    v_cond_big = v_uncond + 10.0
    wd_big = ConditionalWeightDiffusion(
        WeightDiffusionConfig(cfg_dropout=0.15, guidance_scale=1.5, cfg_delta_norm_clip=3.0)
    )
    wd_big._net = _ConstantVelocityStub(v_cond_big, v_uncond)  # type: ignore[assignment]
    z_big = wd_big._integrate_ode(z0, cond, steps=1, guidance_scale=1.5)
    expected_big = v_cond_big + 0.5 * 3.0  # 1-step Euler from z0=0
    assert float(torch.max(torch.abs(z_big - expected_big.unsqueeze(0))).item()) < 1e-5

    # Case 4: w = 0.0 returns exact unconditional integration regardless of tight clip.
    z_w0 = wd_tight._integrate_ode(z0, cond, steps=4, guidance_scale=0.0)
    assert float(torch.max(torch.abs(z_w0 - v_uncond.unsqueeze(0))).item()) < 1e-6
