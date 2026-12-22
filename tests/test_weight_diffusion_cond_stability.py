"""Unit, backward-compatibility, OFAT, and outlier-stability tests for ConditionalWeightDiffusion (R1-A.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

from ghost.core.types import GhostGraph
from ghost.genesis.weight_diffusion import (
    ConditionalWeightDiffusion,
    WeightDiffusionConfig,
    _ConditionalVelocityNet,
)


def _make_ring_ghost(n_nodes: int = 24, k_half: int = 2, seed: int = 0) -> GhostGraph:
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(n_nodes):
        for step in range(1, k_half + 1):
            for nb in ((i + step) % n_nodes, (i - step) % n_nodes):
                edges.append((i, nb))
                weights.append(float(np.clip((0.9 if step == 1 else 0.5) + rng.normal(0.0, 0.02), 0.1, 1.5)))
    return GhostGraph(
        world_id="ring_test",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("s1", "s2"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.10,
        null_baseline_std=0.02,
        calibrated_alignment_score=0.80,
    )


def _make_clustered_ghost(n_nodes: int = 24, n_clusters: int = 4, seed: int = 10) -> GhostGraph:
    rng = np.random.default_rng(seed)
    csz = n_nodes // n_clusters
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for c in range(n_clusters):
        lo = c * csz
        hi = (c + 1) * csz if c < n_clusters - 1 else n_nodes
        for i in range(lo, hi):
            for j in range(lo, hi):
                if i != j:
                    edges.append((i, j))
                    weights.append(float(np.clip(0.35 + rng.normal(0.0, 0.03), 0.05, 1.0)))
    for c in range(n_clusters):
        u = c * csz
        v = ((c + 1) % n_clusters) * csz + 1
        edges.extend([(u, v), (v, u)])
        weights.extend([0.2, 0.2])
    return GhostGraph(
        world_id="cluster_test",
        anchor_ids=np.arange(n_nodes, dtype=np.int64),
        source_ids=("s1", "s2"),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.15,
        null_baseline_std=0.03,
        calibrated_alignment_score=0.45,
    )


def _build_small_corpus(n_per_mode: int = 4, weight_dim: int = 20) -> tuple[np.ndarray, list[GhostGraph]]:
    rng = np.random.default_rng(2026)
    base_a = rng.standard_normal(weight_dim) * 0.5
    base_b = rng.standard_normal(weight_dim) * 0.5 + 1.0
    weights: list[np.ndarray] = []
    graphs: list[GhostGraph] = []
    for i in range(n_per_mode):
        weights.append(base_a + rng.standard_normal(weight_dim) * 0.05)
        graphs.append(_make_ring_ghost(seed=100 + i))
    for i in range(n_per_mode):
        weights.append(base_b + rng.standard_normal(weight_dim) * 0.05)
        graphs.append(_make_clustered_ghost(seed=200 + i))
    return np.asarray(weights, dtype=np.float32), graphs


def test_weight_diffusion_config_backward_compat_and_roundtrip() -> None:
    legacy_payload: dict[str, Any] = {
        "latent_dim": 8,
        "hidden_dim": 32,
        "n_blocks": 2,
        "diffusion_steps": 10,
        "epochs": 5,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "cfg_dropout": 0.1,
        "guidance_scale": 1.2,
        "grad_clip_norm": 5.0,
        "seed": 3,
    }
    cfg_legacy = WeightDiffusionConfig.from_dict(legacy_payload)
    assert cfg_legacy.cond_z_clip is None
    assert cfg_legacy.use_cond_layernorm is False

    cfg_default = WeightDiffusionConfig()
    assert cfg_default.cond_z_clip is None
    assert cfg_default.use_cond_layernorm is False

    cfg_new = WeightDiffusionConfig(cond_z_clip=10.0, use_cond_layernorm=True)
    as_dict = cfg_new.to_dict()
    assert as_dict["cond_z_clip"] == 10.0
    assert as_dict["use_cond_layernorm"] is True
    assert WeightDiffusionConfig.from_dict(as_dict) == cfg_new


@pytest.mark.parametrize("bad_clip", [0.0, -1.0, -1e-6, float("nan"), float("inf"), float("-inf"), True, False, "10.0"])
def test_weight_diffusion_config_rejects_invalid_cond_z_clip(bad_clip: Any) -> None:
    with pytest.raises(ValueError, match="cond_z_clip"):
        WeightDiffusionConfig(cond_z_clip=bad_clip)
    with pytest.raises(ValueError, match="cond_z_clip"):
        WeightDiffusionConfig.from_dict({"cond_z_clip": bad_clip})


@pytest.mark.parametrize("bad_ln", [1, 0, "true", "false", None, 1.0])
def test_weight_diffusion_config_rejects_invalid_use_cond_layernorm(bad_ln: Any) -> None:
    with pytest.raises(ValueError, match="use_cond_layernorm"):
        WeightDiffusionConfig(use_cond_layernorm=bad_ln)
    with pytest.raises(ValueError, match="use_cond_layernorm"):
        WeightDiffusionConfig.from_dict({"use_cond_layernorm": bad_ln})


def test_velocity_net_state_dict_parity_and_ofat_effects() -> None:
    latent_dim, cond_dim, hidden_dim, n_blocks = 6, 12, 16, 2
    torch.manual_seed(7)
    net_base = _ConditionalVelocityNet(
        latent_dim, cond_dim, hidden_dim, n_blocks, cond_z_clip=None, use_cond_layernorm=False
    )
    base_sd = net_base.state_dict()
    assert all("cond_norm" not in k for k in base_sd.keys())

    net_clip = _ConditionalVelocityNet(
        latent_dim, cond_dim, hidden_dim, n_blocks, cond_z_clip=10.0, use_cond_layernorm=False
    )
    net_clip.load_state_dict(base_sd, strict=True)

    net_ln = _ConditionalVelocityNet(
        latent_dim, cond_dim, hidden_dim, n_blocks, cond_z_clip=None, use_cond_layernorm=True
    )
    ln_sd = net_ln.state_dict()
    assert "cond_norm.weight" in ln_sd and "cond_norm.bias" in ln_sd
    ln_sd_init = {k: v for k, v in ln_sd.items()}
    ln_sd_init.update(base_sd)
    net_ln.load_state_dict(ln_sd_init, strict=True)

    z = torch.randn(4, latent_dim)
    t = torch.tensor([0.1, 0.4, 0.7, 0.9])
    cond_zero = torch.zeros(4, cond_dim)
    cond_extreme = torch.full((4, cond_dim), 200.0)
    cond_extreme[1::2] = -200.0

    # CFG consistency: zero condition vector maps strictly to zero through tanh clipping.
    out_base_zero = net_base(z, t, cond_zero)
    out_clip_zero = net_clip(z, t, cond_zero)
    assert torch.equal(out_base_zero, out_clip_zero)

    # OFAT #1: cond_z_clip alone clamps extreme inputs and saturates gradients wrt cond.
    c_emb_base = net_base.cond_mlp(cond_extreme)
    c_emb_clip = net_clip.cond_mlp(10.0 * torch.tanh(cond_extreme / 10.0))
    assert float(torch.norm(c_emb_clip).item()) < float(torch.norm(c_emb_base).item()) * 0.2

    ce_base_in = cond_extreme.clone().detach().requires_grad_(True)
    ce_clip_in = cond_extreme.clone().detach().requires_grad_(True)
    out_base_ext = net_base(z, t, ce_base_in)
    out_clip_ext = net_clip(z, t, ce_clip_in)
    assert not torch.allclose(out_base_ext, out_clip_ext)

    out_base_ext.pow(2).sum().backward()
    out_clip_ext.pow(2).sum().backward()
    assert ce_base_in.grad is not None and ce_clip_in.grad is not None
    grad_base_norm = float(torch.norm(ce_base_in.grad).item())
    grad_clip_norm = float(torch.norm(ce_clip_in.grad).item())
    assert grad_base_norm > 0.0
    assert grad_clip_norm < 1e-4

    # OFAT #2: use_cond_layernorm alone normalizes c_emb to sqrt(hidden_dim) per sample.
    out_ln_ext = net_ln(z, t, cond_extreme)
    assert not torch.allclose(out_base_ext.detach(), out_ln_ext.detach())
    c_emb_ln = net_ln.cond_norm(net_ln.cond_mlp(cond_extreme))  # type: ignore[misc]
    expected_row_norm = math.sqrt(float(hidden_dim))
    row_norms = torch.norm(c_emb_ln, dim=-1).detach().cpu().numpy()
    np.testing.assert_allclose(row_norms, np.full(4, expected_row_norm), atol=1e-4, rtol=1e-4)
    row_means = c_emb_ln.mean(dim=-1).detach().cpu().numpy()
    np.testing.assert_allclose(row_means, np.zeros(4), atol=1e-5, rtol=0.0)


def test_legacy_safetensors_checkpoint_loads_without_new_keys(tmp_path: Path) -> None:
    weights, graphs = _build_small_corpus()
    cfg = WeightDiffusionConfig(
        latent_dim=4,
        hidden_dim=24,
        n_blocks=2,
        diffusion_steps=8,
        epochs=15,
        batch_size=8,
        seed=11,
    )
    model = ConditionalWeightDiffusion(cfg)
    model.fit(weights, graphs)
    test_g = _make_ring_ghost(seed=999)
    expected_w = model.sample_weights(test_g, seed=42)

    orig_path = tmp_path / "orig.safetensors"
    legacy_path = tmp_path / "legacy.safetensors"
    model.save(orig_path)

    # Strip new config keys to simulate a pre-R1-A.2 safetensors checkpoint.
    with safe_open(str(orig_path), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata())
        tensors = {k: handle.get_tensor(k).clone() for k in handle.keys()}
    cfg_json = json.loads(meta["config_json"])
    cfg_json.pop("cond_z_clip", None)
    cfg_json.pop("use_cond_layernorm", None)
    meta["config_json"] = json.dumps(cfg_json, sort_keys=True, allow_nan=False)
    safetensors_save_file(tensors, str(legacy_path), metadata=meta)

    reloaded = ConditionalWeightDiffusion.load(legacy_path)
    assert reloaded.config.cond_z_clip is None
    assert reloaded.config.use_cond_layernorm is False
    reloaded_w = reloaded.sample_weights(test_g, seed=42)
    np.testing.assert_allclose(reloaded_w, expected_w, atol=1e-6, rtol=0.0)


def test_extreme_ood_condition_outlier_stability_and_safetensors_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, graphs = _build_small_corpus()
    corpus_mean_l2 = float(np.mean(np.linalg.norm(weights.astype(np.float64), axis=1)))
    cfg = WeightDiffusionConfig(
        latent_dim=4,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=16,
        epochs=40,
        batch_size=8,
        seed=23,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
    )
    model = ConditionalWeightDiffusion(cfg)
    model.fit(weights, graphs)
    cond_dim = model._conditioner.feature_dim
    dummy_g = _make_ring_ghost(seed=777)

    # Save & reload stabilized checkpoint via safetensors (exact round-trip).
    ckpt_path = tmp_path / "stabilized.safetensors"
    model.save(ckpt_path)
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)
    assert reloaded.config.cond_z_clip == 10.0
    assert reloaded.config.use_cond_layernorm is True

    w_normal_orig = model.sample_weights(dummy_g, seed=55)
    w_normal_reload = reloaded.sample_weights(dummy_g, seed=55)
    np.testing.assert_allclose(w_normal_reload, w_normal_orig, atol=1e-6, rtol=0.0)

    # Inject extreme OOD standardized condition vectors (+200, -200, +1e4, -1e4).
    for magnitude in (200.0, 1e4):
        extreme_vec = np.empty(cond_dim, dtype=np.float32)
        extreme_vec[0::2] = magnitude
        extreme_vec[1::2] = -magnitude

        monkeypatch.setattr(model._conditioner, "transform", lambda _g, v=extreme_vec: v.copy())
        monkeypatch.setattr(reloaded._conditioner, "transform", lambda _g, v=extreme_vec: v.copy())

        w_orig = model.sample_weights(dummy_g, seed=99)
        w_reload = reloaded.sample_weights(dummy_g, seed=99)
        assert bool(np.all(np.isfinite(w_orig)))
        assert bool(np.all(np.isfinite(w_reload)))
        np.testing.assert_allclose(w_reload, w_orig, atol=1e-6, rtol=0.0)

        w_norm = float(np.linalg.norm(w_orig.astype(np.float64)))
        assert w_norm < corpus_mean_l2 * 3.0, (
            f"Stabilized sample norm blew up at |z|={magnitude}: norm={w_norm:.3f}, "
            f"corpus_mean_l2={corpus_mean_l2:.3f}"
        )


def test_ood_decay_config_backward_compat_and_roundtrip() -> None:
    legacy_payload: dict[str, Any] = {
        "latent_dim": 8,
        "hidden_dim": 32,
        "n_blocks": 2,
        "diffusion_steps": 10,
        "epochs": 5,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "cfg_dropout": 0.1,
        "guidance_scale": 1.2,
        "grad_clip_norm": 5.0,
        "seed": 3,
    }
    cfg_legacy = WeightDiffusionConfig.from_dict(legacy_payload)
    assert cfg_legacy.cond_ood_decay_scale is None
    assert cfg_legacy.cond_ood_decay_threshold == 2.5

    cfg_default = WeightDiffusionConfig()
    assert cfg_default.cond_ood_decay_scale is None
    assert cfg_default.cond_ood_decay_threshold == 2.5

    cfg_new = WeightDiffusionConfig(
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.0,
    )
    as_dict = cfg_new.to_dict()
    assert as_dict["cond_ood_decay_scale"] == 1.5
    assert as_dict["cond_ood_decay_threshold"] == 2.0
    assert WeightDiffusionConfig.from_dict(as_dict) == cfg_new


@pytest.mark.parametrize(
    "bad_scale",
    [0.0, -1.0, -1e-6, float("nan"), float("inf"), float("-inf"), True, False, "1.5"],
)
def test_ood_decay_config_rejects_invalid_scale(bad_scale: Any) -> None:
    with pytest.raises(ValueError, match="cond_ood_decay_scale"):
        WeightDiffusionConfig(cond_ood_decay_scale=bad_scale)
    with pytest.raises(ValueError, match="cond_ood_decay_scale"):
        WeightDiffusionConfig.from_dict({"cond_ood_decay_scale": bad_scale})


@pytest.mark.parametrize(
    "bad_thresh",
    [-1.0, -1e-6, float("nan"), float("inf"), float("-inf"), True, False, "2.5", None],
)
def test_ood_decay_config_rejects_invalid_threshold(bad_thresh: Any) -> None:
    with pytest.raises(ValueError, match="cond_ood_decay_threshold"):
        WeightDiffusionConfig(cond_ood_decay_threshold=bad_thresh)
    with pytest.raises(ValueError, match="cond_ood_decay_threshold"):
        WeightDiffusionConfig.from_dict({"cond_ood_decay_threshold": bad_thresh})


def test_ood_decay_state_dict_parity_normal_exact_and_zero_grad_finite() -> None:
    latent_dim, cond_dim, hidden_dim, n_blocks = 6, 12, 16, 2
    torch.manual_seed(17)
    net_off = _ConditionalVelocityNet(
        latent_dim,
        cond_dim,
        hidden_dim,
        n_blocks,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=None,
        cond_ood_decay_threshold=2.5,
    )
    net_on = _ConditionalVelocityNet(
        latent_dim,
        cond_dim,
        hidden_dim,
        n_blocks,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.5,
    )
    assert list(net_off.state_dict().keys()) == list(net_on.state_dict().keys())
    net_on.load_state_dict(net_off.state_dict(), strict=True)

    z = torch.randn(4, latent_dim)
    t = torch.tensor([0.1, 0.3, 0.6, 0.9])

    # In-distribution region (rms <= 2.5) and cond == 0 must be bit-identical.
    cond_zero = torch.zeros(4, cond_dim, requires_grad=True)
    out_off_zero = net_off(z, t, cond_zero.detach())
    out_on_zero = net_on(z, t, cond_zero)
    assert torch.equal(out_off_zero, out_on_zero)

    out_on_zero.pow(2).sum().backward()
    assert cond_zero.grad is not None
    assert bool(torch.all(torch.isfinite(cond_zero.grad)).item())
    for name, param in net_on.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert bool(torch.all(torch.isfinite(param.grad)).item()), f"Non-finite grad for {name}"

    cond_in_dist = torch.full((4, cond_dim), 2.0)
    cond_boundary = torch.full((4, cond_dim), 2.4999)
    assert torch.equal(net_off(z, t, cond_in_dist), net_on(z, t, cond_in_dist))
    assert torch.equal(net_off(z, t, cond_boundary), net_on(z, t, cond_boundary))

    # Extreme OOD inputs decay smoothly to exact unconditional (cond == 0).
    for mag in (200.0, 1e4):
        cond_ext = torch.full((4, cond_dim), mag)
        cond_ext[1::2] = -mag
        out_ext = net_on(z, t, cond_ext)
        assert torch.allclose(out_ext, out_off_zero, atol=1e-4, rtol=0.0)


def test_ood_decay_legacy_safetensors_roundtrip_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, graphs = _build_small_corpus()
    cfg_on = WeightDiffusionConfig(
        latent_dim=4,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=16,
        epochs=40,
        batch_size=8,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        seed=31,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.5,
    )
    unfitted = ConditionalWeightDiffusion(cfg_on)
    dummy_g = _make_ring_ghost(seed=777)
    with pytest.raises(RuntimeError):
        unfitted.compute_condition_ood_diagnostics(dummy_g)

    model_on = ConditionalWeightDiffusion(cfg_on)
    model_on.fit(weights, graphs)
    diag_normal = model_on.compute_condition_ood_diagnostics(dummy_g)
    expected_keys = {
        "raw_rms_norm",
        "raw_l2_norm",
        "raw_max_abs_z",
        "clipped_max_abs_z",
        "ood_gate",
        "is_ood_attenuated",
    }
    assert set(diag_normal.keys()) == expected_keys
    assert isinstance(diag_normal["is_ood_attenuated"], bool)
    for k in expected_keys - {"is_ood_attenuated"}:
        assert isinstance(diag_normal[k], float)
        assert math.isfinite(diag_normal[k])
    assert diag_normal["raw_rms_norm"] <= 2.5
    assert diag_normal["ood_gate"] == 1.0
    assert diag_normal["is_ood_attenuated"] is False

    # Save & load round-trip preserves config, diagnostics, and sampled weights.
    ckpt_on = tmp_path / "ood_on.safetensors"
    model_on.save(ckpt_on)
    reloaded_on = ConditionalWeightDiffusion.load(ckpt_on)
    assert reloaded_on.config.cond_ood_decay_scale == 1.5
    assert reloaded_on.config.cond_ood_decay_threshold == 2.5
    assert reloaded_on.compute_condition_ood_diagnostics(dummy_g) == pytest.approx(diag_normal)
    w_norm_orig = model_on.sample_weights(dummy_g, seed=19)
    w_norm_rel = reloaded_on.sample_weights(dummy_g, seed=19)
    np.testing.assert_allclose(w_norm_rel, w_norm_orig, atol=1e-6, rtol=0.0)

    # Simulate pre-R1-B checkpoint missing cond_ood_decay_* keys.
    ckpt_legacy = tmp_path / "legacy_pre_r1b.safetensors"
    with safe_open(str(ckpt_on), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata())
        tensors = {k: handle.get_tensor(k).clone() for k in handle.keys()}
    cfg_json = json.loads(meta["config_json"])
    cfg_json.pop("cond_ood_decay_scale", None)
    cfg_json.pop("cond_ood_decay_threshold", None)
    meta["config_json"] = json.dumps(cfg_json, sort_keys=True, allow_nan=False)
    safetensors_save_file(tensors, str(ckpt_legacy), metadata=meta)

    reloaded_legacy = ConditionalWeightDiffusion.load(ckpt_legacy)
    assert reloaded_legacy.config.cond_ood_decay_scale is None
    assert reloaded_legacy.config.cond_ood_decay_threshold == 2.5

    # Compare extreme OOD CFG sampling against true zero-condition unconditional sampling.
    cond_dim = model_on._conditioner.feature_dim
    zero_vec = np.zeros(cond_dim, dtype=np.float32)
    monkeypatch.setattr(model_on._conditioner, "transform", lambda _g, v=zero_vec: v.copy())
    w_uncond = model_on.sample_weights(dummy_g, seed=123, guidance_scale=1.2)

    for magnitude in (200.0, 1e4):
        ext_vec = np.empty(cond_dim, dtype=np.float32)
        ext_vec[0::2] = magnitude
        ext_vec[1::2] = -magnitude

        monkeypatch.setattr(model_on._conditioner, "transform", lambda _g, v=ext_vec: v.copy())
        monkeypatch.setattr(reloaded_on._conditioner, "transform", lambda _g, v=ext_vec: v.copy())
        monkeypatch.setattr(reloaded_legacy._conditioner, "transform", lambda _g, v=ext_vec: v.copy())

        diag_ext = model_on.compute_condition_ood_diagnostics(dummy_g)
        assert diag_ext["ood_gate"] < 1e-4
        assert diag_ext["is_ood_attenuated"] is True
        assert reloaded_on.compute_condition_ood_diagnostics(dummy_g) == pytest.approx(diag_ext)

        diag_legacy_ext = reloaded_legacy.compute_condition_ood_diagnostics(dummy_g)
        assert diag_legacy_ext["ood_gate"] == 1.0
        assert diag_legacy_ext["is_ood_attenuated"] is False

        w_ext = model_on.sample_weights(dummy_g, seed=123, guidance_scale=1.2)
        w_ext_rel = reloaded_on.sample_weights(dummy_g, seed=123, guidance_scale=1.2)
        np.testing.assert_allclose(w_ext_rel, w_ext, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(w_ext, w_uncond, atol=1e-4, rtol=0.0)
