"""Strict unit, AST security, alignment, safetensors, and cross-domain E2E tests (Phase U-1 Batch C)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.types import GhostGraph
from ghost.genesis import (
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    ConditionalWeightDiffusion,
    InputAdapter,
    OutputHead,
    WeightDiffusionConfig,
    align_mlp_to_reference,
    load_canonical_model_safetensors,
    load_canonical_trunk_safetensors,
    save_canonical_model_safetensors,
    save_canonical_trunk_safetensors,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GENESIS_DIR = _REPO_ROOT / "src" / "ghost" / "genesis"
_TARGET_MODULES = (
    _GENESIS_DIR / "weight_codec.py",
    _GENESIS_DIR / "weight_diffusion.py",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ring_ghost(n_nodes: int = 20, k_half: int = 2, seed: int = 0, world_id: str = "ring") -> GhostGraph:
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(n_nodes):
        for step in range(1, k_half + 1):
            for nb in ((i + step) % n_nodes, (i - step) % n_nodes):
                edges.append((i, nb))
                base_w = 0.9 if step == 1 else 0.5
                weights.append(float(np.clip(base_w + rng.normal(0.0, 0.03), 0.1, 1.5)))
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("src_a", "src_b"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=float(0.08 + rng.normal(0.0, 0.002)),
        null_baseline_std=float(max(1e-4, 0.02 + rng.normal(0.0, 0.001))),
        calibrated_alignment_score=float(0.85 + rng.normal(0.0, 0.01)),
    )


def _make_clustered_ghost(
    n_nodes: int = 20,
    n_clusters: int = 4,
    seed: int = 100,
    world_id: str = "cluster",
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
                    weights.append(float(np.clip(0.35 + rng.normal(0.0, 0.03), 0.05, 1.0)))
    for c in range(n_clusters):
        u = c * cluster_size
        v = ((c + 1) % n_clusters) * cluster_size + 1
        edges.extend([(u, v), (v, u)])
        weights.extend([0.2, 0.2])
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("src_x", "src_y"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=float(0.16 + rng.normal(0.0, 0.002)),
        null_baseline_std=float(max(1e-4, 0.04 + rng.normal(0.0, 0.001))),
        calibrated_alignment_score=float(0.45 + rng.normal(0.0, 0.01)),
    )


def _permute_module_hidden_layers(
    module: nn.Module,
    chain: tuple[str, ...],
    rng: np.random.Generator,
) -> None:
    state = {k: v.detach().clone() for k, v in module.state_dict().items()}
    perms: list[np.ndarray] = []
    for idx in range(len(chain) - 1):
        mod = module.get_submodule(chain[idx])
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
    module.load_state_dict(state, strict=True)


def _build_pair_models(cfg: CanonicalTrunkConfig, seed: int) -> tuple[CanonicalTrunkModel, CanonicalTrunkModel]:
    torch.manual_seed(seed)
    phys_adapter = InputAdapter(3, cfg.trunk_in_dim, use_input_norm=True, activation="silu")
    phys_adapter.set_input_stats(
        np.array([0.5, -1.2, 2.0], dtype=np.float32),
        np.array([1.5, 0.7, 2.5], dtype=np.float32),
    )
    phys_trunk = CanonicalMLPTrunk(cfg)
    phys_head = OutputHead(cfg.latent_dim, 3, task_type="regression", use_target_norm=True)
    phys_head.set_target_stats(
        np.array([-0.3, 4.1, 0.9], dtype=np.float32),
        np.array([2.2, 0.5, 1.8], dtype=np.float32),
    )
    phys_model = CanonicalTrunkModel(phys_adapter, phys_trunk, phys_head)

    torch.manual_seed(seed + 100)
    disc_adapter = InputAdapter(118, cfg.trunk_in_dim, use_input_norm=False, activation=None)
    disc_trunk = CanonicalMLPTrunk(cfg)
    disc_head = OutputHead(cfg.latent_dim, 59, task_type="classification", use_target_norm=False)
    disc_model = CanonicalTrunkModel(disc_adapter, disc_trunk, disc_head)

    return phys_model, disc_model


def _snapshot_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _assert_state_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert set(a.keys()) == set(b.keys())
    for k in a:
        assert torch.equal(a[k], b[k]), f"Tensor {k!r} is not bit-identical"


def _read_safetensors_raw(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata() or {})
        tensors = {k: handle.get_tensor(k).clone() for k in handle.keys()}
    return tensors, meta


# ---------------------------------------------------------------------------
# 1. AST Static Security & Boundary Checks
# ---------------------------------------------------------------------------


def test_genesis_weight_modules_ast_security_and_boundaries() -> None:
    """Verify zero forbidden imports or pickle/torch serialization APIs via AST analysis."""
    forbidden_import_prefixes = ("ghost.worlds", "scipy", "pickle")
    forbidden_domain_tokens = ("pendulum", "lorenz", "modular")

    for filepath in _TARGET_MODULES:
        source = filepath.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(filepath))

        torch_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_import_prefixes:
                        assert not (
                            alias.name == prefix or alias.name.startswith(prefix + ".")
                        ), f"Forbidden import {alias.name!r} in {filepath.name}"
                    if alias.name == "torch":
                        torch_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for prefix in forbidden_import_prefixes:
                    assert not (
                        mod == prefix or mod.startswith(prefix + ".")
                    ), f"Forbidden from-import {mod!r} in {filepath.name}"
                if mod == "torch":
                    for alias in node.names:
                        assert alias.name not in {"load", "save"}, (
                            f"Forbidden 'from torch import {alias.name}' in {filepath.name}"
                        )
            elif isinstance(node, ast.Name):
                assert node.id != "pickle", f"Forbidden identifier 'pickle' in {filepath.name}"
                assert node.id != "weights_only", f"Forbidden identifier 'weights_only' in {filepath.name}"
            elif isinstance(node, ast.keyword):
                assert node.arg != "weights_only", (
                    f"Forbidden keyword arg 'weights_only' in {filepath.name}"
                )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                lowered = node.value.lower()
                for token in forbidden_domain_tokens:
                    assert token not in lowered, (
                        f"Forbidden domain string {token!r} found in {filepath.name}: {node.value!r}"
                    )

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"load", "save"}:
                if isinstance(node.value, ast.Name):
                    assert node.value.id not in torch_aliases, (
                        f"Forbidden {node.value.id}.{node.attr} in {filepath.name}"
                    )
            if isinstance(node, ast.Attribute):
                assert node.attr != "weights_only", (
                    f"Forbidden attribute '.weights_only' in {filepath.name}"
                )


# ---------------------------------------------------------------------------
# 2. Shared CanonicalMLPTrunk across Heterogeneous Input/Output Dimensions
# ---------------------------------------------------------------------------


def test_shared_canonical_trunk_between_heterogeneous_domains() -> None:
    """Physics 3D regression & discrete Z_59 classification share exact trunk manifest and isolate adapters/heads."""
    cfg = CanonicalTrunkConfig(trunk_in_dim=32, hidden_dims=(24, 16), latent_dim=12, activation="gelu")
    phys_model, disc_model = _build_pair_models(cfg, seed=7)

    # Buffers match adapter/head configuration strictly.
    assert hasattr(phys_model.input_adapter, "input_mean")
    assert hasattr(phys_model.input_adapter, "input_std")
    assert hasattr(phys_model.output_head, "target_mean")
    assert hasattr(phys_model.output_head, "target_std")
    assert not hasattr(disc_model.input_adapter, "input_mean")
    assert not hasattr(disc_model.input_adapter, "input_std")
    assert not hasattr(disc_model.output_head, "target_mean")
    assert not hasattr(disc_model.output_head, "target_std")

    m_phys = phys_model.trunk_manifest()
    m_disc = disc_model.trunk_manifest()
    assert m_phys == m_disc
    assert m_phys.to_json() == m_disc.to_json()
    for name in m_phys.param_names:
        assert not name.startswith("input_adapter")
        assert not name.startswith("output_head")
        assert "proj." not in name
        assert "head." not in name
        assert "mean" not in name
        assert "std" not in name

    phys_adapter_before = _snapshot_state(phys_model.input_adapter)
    phys_head_before = _snapshot_state(phys_model.output_head)
    disc_adapter_before = _snapshot_state(disc_model.input_adapter)
    disc_head_before = _snapshot_state(disc_model.output_head)
    phys_trunk_orig = _snapshot_state(phys_model.trunk)
    disc_trunk_orig = _snapshot_state(disc_model.trunk)

    # Transfer physics -> discrete.
    w_phys = phys_model.pack_trunk_weights()
    disc_model.unpack_trunk_weights(w_phys)
    _assert_state_equal(_snapshot_state(disc_model.trunk), phys_trunk_orig)
    _assert_state_equal(_snapshot_state(disc_model.input_adapter), disc_adapter_before)
    _assert_state_equal(_snapshot_state(disc_model.output_head), disc_head_before)

    # Transfer discrete (original weights) -> physics.
    disc_model.unpack_trunk_weights(
        np.concatenate([v.detach().cpu().numpy().reshape(-1) for v in disc_trunk_orig.values()]).astype(
            np.float32
        )
    )
    w_disc = disc_model.pack_trunk_weights()
    phys_model.unpack_trunk_weights(w_disc)
    _assert_state_equal(_snapshot_state(phys_model.trunk), disc_trunk_orig)
    _assert_state_equal(_snapshot_state(phys_model.input_adapter), phys_adapter_before)
    _assert_state_equal(_snapshot_state(phys_model.output_head), phys_head_before)

    # Forward API consistency and feature dictionary contract.
    torch.manual_seed(11)
    x_phys = torch.randn(5, 3)
    out_phys, feats_phys = phys_model.forward_with_features(x_phys)
    norm_phys = phys_model.forward_normalized(x_phys)
    assert out_phys.shape == (5, 3)
    assert norm_phys.shape == (5, 3)
    assert tuple(feats_phys.keys()) == ("adapter", "layer_1", "layer_2", "latent")
    assert torch.allclose(
        out_phys,
        norm_phys * phys_model.output_head.target_std + phys_model.output_head.target_mean,
        atol=1e-6,
    )
    assert torch.equal(out_phys, phys_model(x_phys))

    x_disc = torch.randn(4, 118)
    out_disc, feats_disc = disc_model.forward_with_features(x_disc)
    norm_disc = disc_model.forward_normalized(x_disc)
    assert out_disc.shape == (4, 59)
    assert torch.equal(out_disc, norm_disc)
    assert tuple(feats_disc.keys()) == ("adapter", "layer_1", "layer_2", "latent")


# ---------------------------------------------------------------------------
# 3. CanonicalMLPTrunk Neuron Alignment Function Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_probe_inputs", [False, True])
def test_canonical_trunk_alignment_function_invariance(use_probe_inputs: bool) -> None:
    """Aligning a randomly neuron-permuted CanonicalMLPTrunk recovers weights and preserves model output."""
    cfg = CanonicalTrunkConfig(trunk_in_dim=20, hidden_dims=(18, 14), latent_dim=10, activation="gelu")
    ref_model, _ = _build_pair_models(cfg, seed=21)
    tgt_model, _ = _build_pair_models(cfg, seed=21)
    tgt_model.load_state_dict(ref_model.state_dict(), strict=True)

    chain = ref_model.trunk.linear_layer_chain
    assert chain == ("layer_1", "layer_2", "latent")

    rng = np.random.default_rng(303 if not use_probe_inputs else 404)
    _permute_module_hidden_layers(tgt_model.trunk, chain, rng)

    w_ref = ref_model.pack_trunk_weights()
    w_before = tgt_model.pack_trunk_weights()
    dist_before = float(np.linalg.norm(w_before - w_ref))
    assert dist_before > 1.0

    torch.manual_seed(77)
    x_eval = torch.randn(64, 3)
    with torch.no_grad():
        h_probe = ref_model.input_adapter(x_eval)
        z_before = tgt_model.trunk(h_probe).clone()
        y_before = tgt_model(x_eval).clone()

    probe = h_probe if use_probe_inputs else None
    align_mlp_to_reference(tgt_model.trunk, ref_model.trunk, chain, probe_inputs=probe, max_iters=15)

    with torch.no_grad():
        z_after = tgt_model.trunk(h_probe)
        y_after = tgt_model(x_eval)

    assert float(torch.max(torch.abs(z_after - z_before)).item()) < 1e-5
    assert float(torch.max(torch.abs(y_after - y_before)).item()) < 1e-5

    w_after = tgt_model.pack_trunk_weights()
    dist_after = float(np.linalg.norm(w_after - w_ref))
    assert dist_after < 1e-5, f"Expected exact recovery: before={dist_before:.4f}, after={dist_after:.6f}"


# ---------------------------------------------------------------------------
# 4. Safetensors Round-trip & Strict Corruption Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden_dims", [(16,), (16, 12, 8)])
@pytest.mark.parametrize("activation", ["gelu", "silu", "relu", "tanh"])
def test_canonical_trunk_safetensors_roundtrip(
    tmp_path: Path,
    hidden_dims: tuple[int, ...],
    activation: str,
) -> None:
    cfg = CanonicalTrunkConfig(
        trunk_in_dim=10, hidden_dims=hidden_dims, latent_dim=6, activation=activation
    )
    torch.manual_seed(12)
    trunk = CanonicalMLPTrunk(cfg)
    trunk.train()

    adversarial_meta = {
        "format": "spoofed_format_value",
        "trunk_config_json": "{}",
        "nested": {"items": [1, 2, 3], "flag": True},
        "score": 0.75,
    }
    path = tmp_path / f"trunk_{len(hidden_dims)}_{activation}.safetensors"
    saved_path = save_canonical_trunk_safetensors(path, trunk, metadata=adversarial_meta)
    assert saved_path == path

    # Genuine safetensors file with unspoofed header format.
    _, raw_meta = _read_safetensors_raw(path)
    assert raw_meta["format"] == "ghost_canonical_trunk_safetensors_v1"

    loaded_trunk, loaded_meta = load_canonical_trunk_safetensors(path)
    assert loaded_trunk.training is False
    assert loaded_trunk.config == cfg
    assert loaded_meta == adversarial_meta
    _assert_state_equal(_snapshot_state(loaded_trunk), _snapshot_state(trunk))

    x = torch.randn(7, 10)
    with torch.no_grad():
        assert torch.equal(loaded_trunk(x), trunk(x))


def test_canonical_model_safetensors_roundtrip_both_domains(tmp_path: Path) -> None:
    cfg = CanonicalTrunkConfig(trunk_in_dim=12, hidden_dims=(10, 8), latent_dim=6, activation="silu")
    phys_model, disc_model = _build_pair_models(cfg, seed=55)

    for label, model, x in (
        ("phys3d", phys_model, torch.randn(6, 3)),
        ("disc59", disc_model, torch.randn(6, 118)),
    ):
        model.train()
        meta = {"domain_label": label, "format": "user_override_attempt", "version": 3}
        out_path = tmp_path / f"{label}.safetensors"
        save_canonical_model_safetensors(out_path, model, metadata=meta)

        _, raw_meta = _read_safetensors_raw(out_path)
        assert raw_meta["format"] == "ghost_canonical_model_safetensors_v1"

        reloaded, loaded_meta = load_canonical_model_safetensors(out_path)
        assert reloaded.training is False
        assert loaded_meta == meta
        assert reloaded.input_adapter.config_dict() == model.input_adapter.config_dict()
        assert reloaded.trunk.config == model.trunk.config
        assert reloaded.output_head.config_dict() == model.output_head.config_dict()
        _assert_state_equal(_snapshot_state(reloaded), _snapshot_state(model))
        with torch.no_grad():
            assert torch.equal(reloaded(x), model(x))


def test_safetensors_corruption_and_error_handling(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.safetensors"
    with pytest.raises(FileNotFoundError):
        load_canonical_trunk_safetensors(missing)
    with pytest.raises(FileNotFoundError):
        load_canonical_model_safetensors(missing)
    with pytest.raises(FileNotFoundError):
        ConditionalWeightDiffusion.load(missing)

    # Unfitted diffusion save must fail.
    with pytest.raises(RuntimeError):
        ConditionalWeightDiffusion().save(tmp_path / "unfitted.safetensors")

    # Random garbage bytes & legacy torch pickle payload must raise ValueError (no fallback).
    garbage = tmp_path / "garbage.safetensors"
    garbage.write_bytes(b"not-a-safetensors-file-at-all-12345")
    legacy_pt = tmp_path / "legacy.pt"
    torch.save({"format": "ghost_conditional_weight_diffusion_v1", "payload": 1}, legacy_pt)

    for bad_path in (garbage, legacy_pt):
        with pytest.raises(ValueError):
            load_canonical_trunk_safetensors(bad_path)
        with pytest.raises(ValueError):
            load_canonical_model_safetensors(bad_path)
        with pytest.raises(ValueError):
            ConditionalWeightDiffusion.load(bad_path)

    # Prepare valid trunk and model safetensors for targeted tampering tests.
    cfg = CanonicalTrunkConfig(trunk_in_dim=6, hidden_dims=(8,), latent_dim=4, activation="relu")
    phys_model, _ = _build_pair_models(cfg, seed=9)
    trunk_path = save_canonical_trunk_safetensors(tmp_path / "valid_trunk.safetensors", phys_model.trunk)
    model_path = save_canonical_model_safetensors(tmp_path / "valid_model.safetensors", phys_model)

    trunk_tensors, trunk_meta = _read_safetensors_raw(trunk_path)
    model_tensors, model_meta = _read_safetensors_raw(model_path)

    # Metadata validation on save.
    with pytest.raises(ValueError):
        save_canonical_trunk_safetensors(tmp_path / "bad_meta1.safetensors", phys_model.trunk, metadata="oops")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        save_canonical_trunk_safetensors(
            tmp_path / "bad_meta2.safetensors", phys_model.trunk, metadata={"bad": float("nan")}
        )
    with pytest.raises(ValueError):
        save_canonical_trunk_safetensors(
            tmp_path / "bad_meta3.safetensors", phys_model.trunk, metadata={123: "non_str_key"}  # type: ignore[dict-item]
        )

    # Non-finite weight on save.
    nan_trunk = CanonicalMLPTrunk(cfg)
    with torch.no_grad():
        nan_trunk.layer_1.weight[0, 0] = float("nan")
    with pytest.raises(ValueError):
        save_canonical_trunk_safetensors(tmp_path / "nan_trunk.safetensors", nan_trunk)

    # Tampered trunk files.
    tampered_fmt = tmp_path / "trunk_bad_fmt.safetensors"
    safetensors_save_file(trunk_tensors, str(tampered_fmt), metadata={**trunk_meta, "format": "wrong"})
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_fmt)

    tampered_missing_meta = tmp_path / "trunk_missing_meta.safetensors"
    meta_no_user = {k: v for k, v in trunk_meta.items() if k != "user_metadata_json"}
    safetensors_save_file(trunk_tensors, str(tampered_missing_meta), metadata=meta_no_user)
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_missing_meta)

    tampered_extra_meta = tmp_path / "trunk_extra_meta.safetensors"
    safetensors_save_file(trunk_tensors, str(tampered_extra_meta), metadata={**trunk_meta, "extra": "x"})
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_extra_meta)

    tampered_missing_key = tmp_path / "trunk_missing_tensor.safetensors"
    safetensors_save_file(
        {k: v for k, v in trunk_tensors.items() if k != "latent.bias"},
        str(tampered_missing_key),
        metadata=trunk_meta,
    )
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_missing_key)

    tampered_shape = tmp_path / "trunk_bad_shape.safetensors"
    bad_shape_tensors = dict(trunk_tensors)
    bad_shape_tensors["latent.bias"] = torch.zeros(99, dtype=torch.float32)
    safetensors_save_file(bad_shape_tensors, str(tampered_shape), metadata=trunk_meta)
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_shape)

    tampered_inf = tmp_path / "trunk_inf.safetensors"
    inf_tensors = dict(trunk_tensors)
    inf_tensors["layer_1.weight"] = inf_tensors["layer_1.weight"].clone()
    inf_tensors["layer_1.weight"][0, 0] = float("inf")
    safetensors_save_file(inf_tensors, str(tampered_inf), metadata=trunk_meta)
    with pytest.raises(ValueError):
        load_canonical_trunk_safetensors(tampered_inf)

    # Tampered model std buffer <= 0.
    tampered_std = tmp_path / "model_bad_std.safetensors"
    bad_std_tensors = dict(model_tensors)
    bad_std_tensors["input_adapter.input_std"] = torch.zeros_like(
        bad_std_tensors["input_adapter.input_std"]
    )
    safetensors_save_file(bad_std_tensors, str(tampered_std), metadata=model_meta)
    with pytest.raises(ValueError):
        load_canonical_model_safetensors(tampered_std)


def test_weight_diffusion_safetensors_tampering_rejected(tmp_path: Path) -> None:
    graphs = [_make_ring_ghost(seed=i) for i in range(3)] + [
        _make_clustered_ghost(seed=50 + i) for i in range(3)
    ]
    rng = np.random.default_rng(1)
    weights = rng.normal(0.0, 0.2, size=(6, 16)).astype(np.float32)
    cfg = WeightDiffusionConfig(latent_dim=4, hidden_dim=16, n_blocks=1, diffusion_steps=4, epochs=5, batch_size=3)
    wd = ConditionalWeightDiffusion(cfg)
    wd.fit(weights, graphs)

    # Save with .pt extension still produces valid safetensors readable via safe_open.
    pt_path = tmp_path / "wd_legacy_ext.pt"
    wd.save(pt_path)
    tensors, meta = _read_safetensors_raw(pt_path)
    assert meta["format"] == "ghost_conditional_weight_diffusion_safetensors_v2"
    reloaded = ConditionalWeightDiffusion.load(pt_path)
    np.testing.assert_allclose(
        reloaded.sample_weights(graphs[0], seed=5),
        wd.sample_weights(graphs[0], seed=5),
        atol=1e-6,
        rtol=0.0,
    )

    # Format mismatch, bad dimensions, missing tensor, extra tensor, non-finite stat, zero std.
    cases: list[tuple[dict[str, torch.Tensor], dict[str, str]]] = [
        (tensors, {**meta, "format": "ghost_conditional_weight_diffusion_v1"}),
        (tensors, {**meta, "raw_weight_dim": "0"}),
        (tensors, {**meta, "effective_latent_dim": "-1"}),
        (tensors, {**meta, "effective_latent_dim": "999"}),
        ({k: v for k, v in tensors.items() if k != "stats.weight_mean"}, meta),
        ({**tensors, "extra.tensor": torch.zeros(1)}, meta),
        (
            {
                **tensors,
                "stats.svd_components": torch.full_like(tensors["stats.svd_components"], float("nan")),
            },
            meta,
        ),
        (
            {**tensors, "stats.latent_std": torch.zeros_like(tensors["stats.latent_std"])},
            meta,
        ),
    ]
    for idx, (t_map, m_map) in enumerate(cases):
        bad_path = tmp_path / f"wd_tampered_{idx}.safetensors"
        safetensors_save_file(t_map, str(bad_path), metadata=m_map)
        with pytest.raises(ValueError):
            ConditionalWeightDiffusion.load(bad_path)


# ---------------------------------------------------------------------------
# 5. Unified 2-Domain ConditionalWeightDiffusion + safetensors E2E
# ---------------------------------------------------------------------------


def test_unified_cross_domain_weight_diffusion_safetensors_e2e(tmp_path: Path) -> None:
    """Single ConditionalWeightDiffusion fits 3D + Z_59 shared trunk weights and round-trips via safetensors."""
    trunk_cfg = CanonicalTrunkConfig(
        trunk_in_dim=8, hidden_dims=(12, 12), latent_dim=6, activation="gelu"
    )
    phys_models: list[CanonicalTrunkModel] = []
    disc_models: list[CanonicalTrunkModel] = []
    graphs: list[GhostGraph] = []

    for i in range(4):
        pm, _ = _build_pair_models(trunk_cfg, seed=100 + i)
        phys_models.append(pm)
        graphs.append(_make_ring_ghost(n_nodes=20, k_half=2, seed=200 + i, world_id=f"phys_{i}"))

    for i in range(4):
        _, dm = _build_pair_models(trunk_cfg, seed=300 + i)
        disc_models.append(dm)
        graphs.append(_make_clustered_ghost(n_nodes=20, n_clusters=4, seed=400 + i, world_id=f"disc_{i}"))

    ref_trunk = phys_models[0].trunk
    chain = ref_trunk.linear_layer_chain
    for m in phys_models[1:] + disc_models:
        align_mlp_to_reference(m.trunk, ref_trunk, chain, probe_inputs=None, max_iters=10)

    train_weights = np.stack([m.pack_trunk_weights() for m in phys_models + disc_models], axis=0)
    wd_cfg = WeightDiffusionConfig(
        latent_dim=6,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=8,
        epochs=15,
        batch_size=4,
        lr=3e-3,
        seed=13,
    )
    wd = ConditionalWeightDiffusion(wd_cfg)
    result = wd.fit(train_weights, graphs)
    assert result.raw_weight_dim == train_weights.shape[1]

    ckpt_path = tmp_path / "unified_wd.safetensors"
    wd.save(ckpt_path)

    _, raw_meta = _read_safetensors_raw(ckpt_path)
    assert raw_meta["format"] == "ghost_conditional_weight_diffusion_safetensors_v2"
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)

    unseen_phys_graph = _make_ring_ghost(n_nodes=20, k_half=2, seed=9001, world_id="unseen_phys")
    unseen_disc_graph = _make_clustered_ghost(n_nodes=20, n_clusters=4, seed=9002, world_id="unseen_disc")

    w_phys_orig = wd.sample_weights(unseen_phys_graph, seed=777)
    w_phys_reload = reloaded.sample_weights(unseen_phys_graph, seed=777)
    w_disc_orig = wd.sample_weights(unseen_disc_graph, seed=888)
    w_disc_reload = reloaded.sample_weights(unseen_disc_graph, seed=888)

    np.testing.assert_allclose(w_phys_reload, w_phys_orig, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(w_disc_reload, w_disc_orig, atol=1e-6, rtol=0.0)

    eval_phys, eval_disc = _build_pair_models(trunk_cfg, seed=999)
    phys_adapter_snap = _snapshot_state(eval_phys.input_adapter)
    phys_head_snap = _snapshot_state(eval_phys.output_head)
    disc_adapter_snap = _snapshot_state(eval_disc.input_adapter)
    disc_head_snap = _snapshot_state(eval_disc.output_head)

    eval_phys.unpack_trunk_weights(w_phys_reload)
    eval_disc.unpack_trunk_weights(w_disc_reload)

    _assert_state_equal(_snapshot_state(eval_phys.input_adapter), phys_adapter_snap)
    _assert_state_equal(_snapshot_state(eval_phys.output_head), phys_head_snap)
    _assert_state_equal(_snapshot_state(eval_disc.input_adapter), disc_adapter_snap)
    _assert_state_equal(_snapshot_state(eval_disc.output_head), disc_head_snap)

    with torch.no_grad():
        y_phys = eval_phys(torch.randn(5, 3))
        y_disc = eval_disc(torch.randn(5, 118))
    assert y_phys.shape == (5, 3) and bool(torch.all(torch.isfinite(y_phys)).item())
    assert y_disc.shape == (5, 59) and bool(torch.all(torch.isfinite(y_disc)).item())


# ---------------------------------------------------------------------------
# 6. Strict Input Validation Tests
# ---------------------------------------------------------------------------


def test_canonical_trunk_config_strict_validation() -> None:
    cfg = CanonicalTrunkConfig(trunk_in_dim=8, hidden_dims=[16, 12], latent_dim=4, activation="tanh")  # type: ignore[arg-type]
    assert cfg.hidden_dims == (16, 12)
    assert isinstance(cfg.hidden_dims, tuple)
    assert CanonicalTrunkConfig.from_json(cfg.to_json()) == cfg

    for bad_dim in (True, False, 0, -4, 4.0, "4", None):
        with pytest.raises(ValueError):
            CanonicalTrunkConfig(trunk_in_dim=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CanonicalTrunkConfig(latent_dim=bad_dim)  # type: ignore[arg-type]

    for bad_hidden in ((), [], "8", b"8", (True,), (0,), (-2,), (8.5,), {8: 8}, 8):
        with pytest.raises(ValueError):
            CanonicalTrunkConfig(hidden_dims=bad_hidden)  # type: ignore[arg-type]

    for bad_act in ("GELU", " gelu ", "leaky_relu", "", None, 123):
        with pytest.raises(ValueError):
            CanonicalTrunkConfig(activation=bad_act)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        CanonicalTrunkConfig.from_dict("not_a_dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CanonicalTrunkConfig.from_dict({"trunk_in_dim": 8, "hidden_dims": [8], "latent_dim": 4})
    with pytest.raises(ValueError):
        CanonicalTrunkConfig.from_json('{"trunk_in_dim": 8, "hidden_dims": [NaN], "latent_dim": 4, "activation": "gelu"}')
    with pytest.raises(ValueError):
        CanonicalTrunkConfig.from_json(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CanonicalTrunkConfig.from_json(json.dumps([1, 2, 3]))


def test_input_adapter_output_head_and_model_strict_validation() -> None:
    # InputAdapter constructor checks.
    for bad_dim in (True, 0, -1, 3.0, "3"):
        with pytest.raises(ValueError):
            InputAdapter(bad_dim, 8)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            InputAdapter(3, bad_dim)  # type: ignore[arg-type]
    for bad_bool in (1, 0, "true", None):
        with pytest.raises(ValueError):
            InputAdapter(3, 8, use_input_norm=bad_bool)  # type: ignore[arg-type]
    for bad_act in ("GELU", " relu", "elu", 1):
        with pytest.raises(ValueError):
            InputAdapter(3, 8, activation=bad_act)  # type: ignore[arg-type]

    no_norm_adapter = InputAdapter(3, 8, use_input_norm=False)
    with pytest.raises(ValueError):
        no_norm_adapter.set_input_stats(np.zeros(3), np.ones(3))
    with pytest.raises(ValueError):
        no_norm_adapter(torch.randn(2, 4))
    with pytest.raises(ValueError):
        no_norm_adapter(torch.tensor(1.0))

    norm_adapter = InputAdapter(3, 8, use_input_norm=True)
    for bad_mean, bad_std in (
        (np.zeros(2), np.ones(3)),
        (np.zeros(3), np.ones(2)),
        (np.array([np.nan, 0.0, 0.0]), np.ones(3)),
        (np.zeros(3), np.array([1.0, np.inf, 1.0])),
        (np.zeros(3), np.array([1.0, 0.0, 1.0])),
        (np.zeros(3), np.array([1.0, -0.5, 1.0])),
        (np.zeros(3), np.array([1.0, 1e-100, 1.0])),
        (torch.tensor([True, False, True]), torch.ones(3)),
    ):
        with pytest.raises(ValueError):
            norm_adapter.set_input_stats(bad_mean, bad_std)

    with pytest.raises(ValueError):
        InputAdapter.from_config_dict({"input_dim": 3, "trunk_in_dim": 8})

    # OutputHead constructor checks.
    for bad_dim in (True, 0, -2, 2.5):
        with pytest.raises(ValueError):
            OutputHead(bad_dim, 3)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            OutputHead(8, bad_dim)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OutputHead(8, 3, task_type="ranking")
    with pytest.raises(ValueError):
        OutputHead(8, 3, task_type="classification", use_target_norm=True)
    with pytest.raises(ValueError):
        OutputHead(8, 3, use_target_norm=1)  # type: ignore[arg-type]

    cls_head = OutputHead(8, 3, task_type="classification", use_target_norm=False)
    with pytest.raises(ValueError):
        cls_head.set_target_stats(np.zeros(3), np.ones(3))
    with pytest.raises(ValueError):
        cls_head.forward_normalized(torch.randn(2, 7))
    with pytest.raises(ValueError):
        OutputHead.from_config_dict({"latent_dim": 8, "output_dim": 3})

    reg_head = OutputHead(8, 3, task_type="regression", use_target_norm=True)
    with pytest.raises(ValueError):
        reg_head.set_target_stats(np.zeros(3), np.array([1.0, 0.0, 1.0]))

    # CanonicalMLPTrunk & CanonicalTrunkModel checks.
    with pytest.raises(ValueError):
        CanonicalMLPTrunk("bad")  # type: ignore[arg-type]
    cfg = CanonicalTrunkConfig(trunk_in_dim=8, hidden_dims=(6,), latent_dim=4, activation="gelu")
    trunk = CanonicalMLPTrunk(cfg)
    with pytest.raises(ValueError):
        trunk(torch.randn(2, 7))
    with pytest.raises(ValueError):
        trunk.forward_with_features(torch.tensor(0.0))

    bad_in_adapter = InputAdapter(3, 9)
    bad_out_head = OutputHead(5, 3)
    good_in = InputAdapter(3, 8)
    good_out = OutputHead(4, 3)

    with pytest.raises(ValueError):
        CanonicalTrunkModel("bad", trunk, good_out)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CanonicalTrunkModel(good_in, "bad", good_out)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CanonicalTrunkModel(good_in, trunk, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CanonicalTrunkModel(bad_in_adapter, trunk, good_out)
    with pytest.raises(ValueError):
        CanonicalTrunkModel(good_in, trunk, bad_out_head)
