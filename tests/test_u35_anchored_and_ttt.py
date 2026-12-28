"""Comprehensive unit, AST, numerical-extreme, OFAT, contract & E2E tests for Phase U-3.5 Batch U3.5-A."""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ghost.core.types import GhostGraph
from ghost.genesis.canonical_corpus import (
    build_frozen_anchored_output_head,
    build_frozen_orthogonal_input_adapter,
    output_head_fingerprint_sha256,
)
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
)
from ghost.genesis.lora_ttt import (
    LoRASculptTTTConfig,
    LoRASupervisedTTTConfig,
    adapt_lora_supervised_ttt,
    make_matched_l2_random_lora_weights,
    sculpt_lora_from_ghost,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_CORPUS_PATH = REPO_ROOT / "src" / "ghost" / "genesis" / "canonical_corpus.py"
LORA_TTT_PATH = REPO_ROOT / "src" / "ghost" / "genesis" / "lora_ttt.py"
EXP13_SCRIPT = REPO_ROOT / "experiments" / "exp13_u35a_pilot.py"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp13_module() -> Any:
    spec = importlib.util.spec_from_file_location("_test_exp13_u35a_pilot_mod", str(EXP13_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_small_lora_model(
    *,
    input_dim: int = 4,
    d_model: int = 16,
    latent_dim: int = 8,
    output_dim: int = 3,
    task_type: str = "regression",
    use_target_norm: bool = True,
    seed: int = 0,
    init_lora_scale: float = 0.05,
) -> LoRATrunkModel:
    cfg = FixedBasisLoRAConfig(
        backbone_config=CanonicalBackboneConfig(
            d_model=d_model,
            nhead=2,
            dim_feedforward=32,
            n_blocks=2,
            latent_dim=latent_dim,
            base_init_scale=0.1,
        ),
        rank=4,
        alpha=8.0,
        backbone_seed=0,
        basis_seed=100,
    )
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim, d_model, seed=10 + seed, use_input_norm=False
    )
    trunk = FixedBasisLoRATrunk(cfg)
    head = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=20 + seed,
        task_type=task_type,
        use_target_norm=use_target_norm,
        scale=1.0,
    )
    if use_target_norm:
        head.set_target_stats(
            np.zeros(output_dim, dtype=np.float32),
            np.ones(output_dim, dtype=np.float32),
        )
    model = LoRATrunkModel(adapter, trunk, head)
    if init_lora_scale > 0.0:
        rng = np.random.default_rng(1000 + seed)
        n_params = trunk.build_manifest().total_params
        w0 = (rng.standard_normal(n_params) * init_lora_scale).astype(np.float32)
        model.unpack_trunk_weights(w0)
    return model


def _make_synthetic_ghost_and_inputs(
    n_anchors: int = 16,
    input_dim: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, GhostGraph]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_anchors, input_dim)).astype(np.float32)
    edges: list[list[int]] = []
    weights: list[float] = []
    for i in range(n_anchors):
        for offset in (1, 2):
            j = (i + offset) % n_anchors
            a, b = (i, j) if i < j else (j, i)
            if [a, b] not in edges:
                edges.append([a, b])
                weights.append(float(0.5 + 0.5 * ((i + offset) % 3)))
    graph = GhostGraph(
        world_id="synthetic_unit_world",
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        source_ids=("unit_src",),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float32),
        null_baseline_mean=0.1,
        null_baseline_std=0.05,
        calibrated_alignment_score=2.0,
    )
    return x, graph


# ---------------------------------------------------------------------------
# 1. AST Static Checks (Zero bare assert, INV-1 isolation, zero domain strings)
# ---------------------------------------------------------------------------


def test_ast_zero_bare_asserts_inv1_and_domain_agnosticism() -> None:
    for path in (CANONICAL_CORPUS_PATH, LORA_TTT_PATH, EXP13_SCRIPT):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"{path.name} has bare assert(s) at lines {bare_asserts}"

    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    for path in (CANONICAL_CORPUS_PATH, LORA_TTT_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mods = [node.module]
            for mod in mods:
                assert not any(
                    mod == pref or mod.startswith(f"{pref}.") for pref in forbidden_prefixes
                ), f"INV-1 violation in {path.name}: imported {mod!r}"

    # Verify zero hardcoded domain names anywhere in lora_ttt.py.
    ttt_src_lower = LORA_TTT_PATH.read_text(encoding="utf-8").lower()
    for domain_tok in ("pendulum", "lorenz", "maze", "modular", "dyck"):
        assert domain_tok not in ttt_src_lower, (
            f"Hardcoded domain token {domain_tok!r} found in lora_ttt.py"
        )

    # Verify exp13_u35a_pilot.py never imports pickle or calls torch.load/torch.save.
    exp13_tree = ast.parse(EXP13_SCRIPT.read_text(encoding="utf-8"), filename=str(EXP13_SCRIPT))
    for node in ast.walk(exp13_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "pickle"
        elif isinstance(node, ast.Attribute) and node.attr in ("load", "save"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.{node.attr} in {EXP13_SCRIPT.name}")


# ---------------------------------------------------------------------------
# 2. build_frozen_anchored_output_head & output_head_fingerprint_sha256
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("latent_dim", "output_dim", "scale"),
    [(32, 1, 1.0), (32, 3, 0.5), (32, 32, 2.0)],
)
def test_anchored_output_head_row_orthogonal_le_latent(
    latent_dim: int, output_dim: int, scale: float
) -> None:
    head = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=42,
        task_type="regression",
        use_target_norm=True,
        scale=scale,
    )
    w = head.head.weight.detach().cpu().numpy().astype(np.float64)
    b = head.head.bias.detach().cpu().numpy().astype(np.float64)
    assert w.shape == (output_dim, latent_dim)
    assert np.all(np.isfinite(w))

    q = w / scale
    gram_err = float(np.max(np.abs((q @ q.T) - np.eye(output_dim))))
    assert gram_err < 1e-5

    row_norms = np.linalg.norm(w, axis=1)
    assert np.allclose(row_norms, scale, atol=1e-5)

    assert np.all(b == 0.0)
    assert head.head.weight.requires_grad is False
    assert head.head.bias.requires_grad is False
    assert head.training is False


@pytest.mark.parametrize(
    ("latent_dim", "output_dim", "scale"),
    [(32, 59, 1.0), (32, 60, 2.0)],
)
def test_anchored_output_head_column_tight_frame_gt_latent(
    latent_dim: int, output_dim: int, scale: float
) -> None:
    head = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=77,
        task_type="classification",
        use_target_norm=False,
        scale=scale,
    )
    w = head.head.weight.detach().cpu().numpy().astype(np.float64)
    b = head.head.bias.detach().cpu().numpy().astype(np.float64)
    assert w.shape == (output_dim, latent_dim)
    assert np.all(np.isfinite(w))

    factor = scale * np.sqrt(float(output_dim) / float(latent_dim))
    q = w / factor
    col_gram_err = float(np.max(np.abs((q.T @ q) - np.eye(latent_dim))))
    assert col_gram_err < 1e-5

    expected_wtw = (scale ** 2) * (float(output_dim) / float(latent_dim)) * np.eye(latent_dim)
    wtw_err = float(np.max(np.abs((w.T @ w) - expected_wtw)))
    assert wtw_err < 1e-4

    mean_sq_row_norm = float(np.mean(np.sum(w * w, axis=1)))
    assert mean_sq_row_norm == pytest.approx(scale ** 2, rel=1e-5)

    assert np.all(b == 0.0)
    assert head.head.weight.requires_grad is False
    assert head.head.bias.requires_grad is False
    assert head.training is False


def test_anchored_output_head_rng_isolation_reproducibility_and_validation() -> None:
    torch.manual_seed(12345)
    expected_next = torch.rand(6)

    torch.manual_seed(12345)
    h1 = build_frozen_anchored_output_head(32, 59, seed=9, task_type="classification", scale=1.5)
    actual_next = torch.rand(6)
    assert torch.equal(expected_next, actual_next), "Global torch RNG was perturbed!"

    h2 = build_frozen_anchored_output_head(32, 59, seed=9, task_type="classification", scale=1.5)
    h3 = build_frozen_anchored_output_head(32, 59, seed=10, task_type="classification", scale=1.5)
    assert torch.equal(h1.head.weight, h2.head.weight)
    assert not torch.equal(h1.head.weight, h3.head.weight)

    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(0, 3, seed=0)
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 0, seed=0)
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(True, 3, seed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=-1)
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, scale=0.0)
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, scale=-1.0)
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, scale=float("nan"))
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, scale=float("inf"))
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, scale=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(
            32, 3, seed=0, task_type="classification", use_target_norm=True
        )
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(32, 3, seed=0, task_type="unknown")


def test_output_head_fingerprint_determinism_and_sensitivity() -> None:
    h_base = build_frozen_anchored_output_head(
        16, 3, seed=5, task_type="regression", use_target_norm=True, scale=1.0
    )
    h_same = build_frozen_anchored_output_head(
        16, 3, seed=5, task_type="regression", use_target_norm=True, scale=1.0
    )
    fp_base = output_head_fingerprint_sha256(h_base)
    assert len(fp_base) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", fp_base) is not None
    assert fp_base == output_head_fingerprint_sha256(h_same)

    # Weight mutation changes fingerprint
    h_w = copy.deepcopy(h_base)
    with torch.no_grad():
        h_w.head.weight[0, 0] += 1e-4
    assert output_head_fingerprint_sha256(h_w) != fp_base

    # Bias mutation changes fingerprint
    h_b = copy.deepcopy(h_base)
    with torch.no_grad():
        h_b.head.bias[0] += 1e-4
    assert output_head_fingerprint_sha256(h_b) != fp_base

    # target_mean mutation changes fingerprint
    h_m = copy.deepcopy(h_base)
    h_m.set_target_stats(np.array([0.1, 0.0, 0.0], dtype=np.float32), np.ones(3, dtype=np.float32))
    assert output_head_fingerprint_sha256(h_m) != fp_base

    # target_std mutation changes fingerprint
    h_s = copy.deepcopy(h_base)
    h_s.set_target_stats(np.zeros(3, dtype=np.float32), np.array([1.0, 2.0, 1.0], dtype=np.float32))
    assert output_head_fingerprint_sha256(h_s) != fp_base

    # Config difference (use_target_norm=False) changes fingerprint even with same weights
    h_cfg = build_frozen_anchored_output_head(
        16, 3, seed=5, task_type="regression", use_target_norm=False, scale=1.0
    )
    assert output_head_fingerprint_sha256(h_cfg) != fp_base

    # Non-OutputHead rejected
    with pytest.raises(ValueError):
        output_head_fingerprint_sha256(torch.nn.Linear(16, 3))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. make_matched_l2_random_lora_weights
# ---------------------------------------------------------------------------


def test_make_matched_l2_random_lora_weights_contracts() -> None:
    rng = np.random.default_rng(123)
    ref = rng.standard_normal(100).astype(np.float32) * 2.5
    groups = [(0, 25), (25, 60), (60, 100)]

    # Total L2 match (no layer_groups)
    r_tot = make_matched_l2_random_lora_weights(ref, seed=7)
    assert r_tot.shape == ref.shape and r_tot.dtype == np.float32
    assert np.linalg.norm(r_tot.astype(np.float64)) == pytest.approx(
        np.linalg.norm(ref.astype(np.float64)), rel=1e-5
    )

    # Per-group L2 match (and total L2 match)
    r_grp = make_matched_l2_random_lora_weights(ref, seed=7, layer_groups=groups)
    assert r_grp.shape == ref.shape and r_grp.dtype == np.float32
    for s, e in groups:
        assert np.linalg.norm(r_grp[s:e].astype(np.float64)) == pytest.approx(
            np.linalg.norm(ref[s:e].astype(np.float64)), rel=1e-5
        )
    assert np.linalg.norm(r_grp.astype(np.float64)) == pytest.approx(
        np.linalg.norm(ref.astype(np.float64)), rel=1e-5
    )

    # Zero vector returns exact zeros (both global and per-group)
    zeros = np.zeros(100, dtype=np.float32)
    assert np.array_equal(make_matched_l2_random_lora_weights(zeros, seed=1), zeros)
    assert np.array_equal(
        make_matched_l2_random_lora_weights(zeros, seed=1, layer_groups=groups), zeros
    )

    # Mixed zero / non-zero group
    mixed = ref.copy()
    mixed[25:60] = 0.0
    r_mix = make_matched_l2_random_lora_weights(mixed, seed=3, layer_groups=groups)
    assert np.all(r_mix[25:60] == 0.0)
    assert np.linalg.norm(r_mix[0:25].astype(np.float64)) == pytest.approx(
        np.linalg.norm(mixed[0:25].astype(np.float64)), rel=1e-5
    )

    # Seed determinism & distinctness
    r_a = make_matched_l2_random_lora_weights(ref, seed=42, layer_groups=groups)
    r_b = make_matched_l2_random_lora_weights(ref, seed=42, layer_groups=groups)
    r_c = make_matched_l2_random_lora_weights(ref, seed=43, layer_groups=groups)
    assert np.array_equal(r_a, r_b)
    assert not np.allclose(r_a, r_c)

    # Invalid inputs & layer_groups rejected with ValueError
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(ref, seed=0, layer_groups=[(0, 30), (20, 100)])  # overlap
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(ref, seed=0, layer_groups=[(0, 20), (30, 100)])  # gap
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(ref, seed=0, layer_groups=[(0, 101)])  # OOB
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(ref, seed=0, layer_groups=[])
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(np.array([np.nan, 1.0], dtype=np.float32), seed=0)
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(np.array([np.inf, 1.0], dtype=np.float32), seed=0)
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(np.array([True, False]), seed=0)
    with pytest.raises(ValueError):
        make_matched_l2_random_lora_weights(np.zeros((4, 4), dtype=np.float32), seed=0, layer_groups=[(0, 16)])


# ---------------------------------------------------------------------------
# 4. Track 2A (sculpt_lora_from_ghost) & Track 2B (adapt_lora_supervised_ttt)
# ---------------------------------------------------------------------------


def test_track2a_signature_strictly_labelless() -> None:
    sig = inspect.signature(sculpt_lora_from_ghost)
    param_names = list(sig.parameters.keys())
    assert param_names == ["model", "x_ghost", "ghost_graph", "config", "step_callback"]
    for forbidden in ("y", "label", "labels", "target", "targets", "loss_fn"):
        assert forbidden not in param_names


def test_track2a_and_2b_frozen_invariance_and_state_restoration() -> None:
    x_g, graph = _make_synthetic_ghost_and_inputs(n_anchors=16, input_dim=4, seed=1)
    y_g = np.random.default_rng(2).standard_normal((16, 3)).astype(np.float32)

    for track in ("2a", "2b"):
        model = _make_small_lora_model(seed=3)
        pre_head_fp = output_head_fingerprint_sha256(model.output_head)
        pre_backbone_fp = model.trunk.backbone_fingerprint_sha256()

        # Deliberately set mixed training flags and custom requires_grad to verify verbatim restore.
        model.train()
        model.output_head.eval()
        model.input_adapter.proj.weight.requires_grad_(True)
        orig_modes = [(m, bool(m.training)) for m in model.modules()]
        orig_req = {k: bool(p.requires_grad) for k, p in model.named_parameters()}

        if track == "2a":
            res = sculpt_lora_from_ghost(
                model,
                x_g,
                graph,
                LoRASculptTTTConfig(steps=6, lr=5e-3, eval_steps=(0, 3, 6)),
            )
        else:
            def _mse_loss(m: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
                return F.mse_loss(m(xb), yb)

            res = adapt_lora_supervised_ttt(
                model,
                x_g,
                y_g,
                _mse_loss,
                LoRASupervisedTTTConfig(steps=6, lr=5e-3, batch_size=8, eval_steps=(0, 3, 6)),
            )

        assert res.all_finite is True
        assert res.frozen_non_lora_max_abs_diff == 0.0
        assert res.delta_weight_l2 > 0.0
        assert output_head_fingerprint_sha256(model.output_head) == pre_head_fp
        assert model.trunk.backbone_fingerprint_sha256() == pre_backbone_fp

        after_modes = [(m, bool(m.training)) for m in model.modules()]
        after_req = {k: bool(p.requires_grad) for k, p in model.named_parameters()}
        assert after_modes == orig_modes
        assert after_req == orig_req


def test_track2a_ofat_all_hyperparameters_wired() -> None:
    x_g, graph = _make_synthetic_ghost_and_inputs(n_anchors=16, input_dim=4, seed=11)
    base_model = _make_small_lora_model(seed=11, init_lora_scale=0.1)
    base_w = base_model.pack_trunk_weights().copy()

    base_cfg = LoRASculptTTTConfig(
        steps=6,
        lr=3e-3,
        weight_decay=0.0,
        temperature=0.15,
        soft_norm_c=0.5,
        var_weight=0.0,
        var_target=0.5,
        cov_weight=0.0,
        prox_weight=0.0,
        grad_clip_norm=2.0,
        eval_steps=(0, 6),
    )

    def _run(cfg: LoRASculptTTTConfig) -> np.ndarray:
        m = copy.deepcopy(base_model)
        m.unpack_trunk_weights(base_w)
        res = sculpt_lora_from_ghost(m, x_g, graph, cfg)
        assert res.all_finite is True
        return m.pack_trunk_weights()

    w_ref = _run(base_cfg)

    ofat_overrides: list[tuple[str, dict[str, Any]]] = [
        ("lr", {"lr": 1e-2}),
        ("steps", {"steps": 10, "eval_steps": (0, 10)}),
        ("weight_decay", {"weight_decay": 1.0}),
        ("prox_weight", {"prox_weight": 5.0}),
        ("temperature", {"temperature": 0.5}),
        ("soft_norm_c", {"soft_norm_c": 2.5}),
        ("var_weight", {"var_weight": 2.0, "var_target": 1.5}),
        ("cov_weight", {"cov_weight": 1.0}),
        ("grad_clip_norm", {"grad_clip_norm": 1e-4}),
    ]
    for param_name, override in ofat_overrides:
        cfg_dict = base_cfg.to_dict()
        cfg_dict["betas"] = tuple(cfg_dict["betas"])
        cfg_dict["eval_steps"] = tuple(cfg_dict["eval_steps"])
        cfg_dict.update(override)
        w_alt = _run(LoRASculptTTTConfig(**cfg_dict))
        diff = float(np.max(np.abs(w_alt - w_ref)))
        assert diff > 1e-6, f"Track 2A OFAT parameter {param_name!r} had no measurable effect (diff={diff})"


def test_track2b_ofat_all_hyperparameters_wired() -> None:
    rng = np.random.default_rng(21)
    x_tr = rng.standard_normal((32, 4)).astype(np.float32)
    y_tr = rng.standard_normal((32, 3)).astype(np.float32)
    base_model = _make_small_lora_model(seed=21, init_lora_scale=0.1)
    base_w = base_model.pack_trunk_weights().copy()

    def _loss_fn(m: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(m(xb), yb)

    base_cfg = LoRASupervisedTTTConfig(
        steps=6,
        lr=3e-3,
        weight_decay=0.0,
        batch_size=16,
        prox_weight=0.0,
        grad_clip_norm=2.0,
        eval_steps=(0, 6),
        seed=0,
    )

    def _run(cfg: LoRASupervisedTTTConfig) -> np.ndarray:
        m = copy.deepcopy(base_model)
        m.unpack_trunk_weights(base_w)
        res = adapt_lora_supervised_ttt(m, x_tr, y_tr, _loss_fn, cfg)
        assert res.all_finite is True
        return m.pack_trunk_weights()

    w_ref = _run(base_cfg)

    ofat_overrides: list[tuple[str, dict[str, Any]]] = [
        ("lr", {"lr": 1e-2}),
        ("steps", {"steps": 10, "eval_steps": (0, 10)}),
        ("weight_decay", {"weight_decay": 1.0}),
        ("batch_size", {"batch_size": 8}),
        ("prox_weight", {"prox_weight": 5.0}),
        ("grad_clip_norm", {"grad_clip_norm": 1e-4}),
    ]
    for param_name, override in ofat_overrides:
        cfg_dict = base_cfg.to_dict()
        cfg_dict["betas"] = tuple(cfg_dict["betas"])
        cfg_dict["eval_steps"] = tuple(cfg_dict["eval_steps"])
        cfg_dict.update(override)
        w_alt = _run(LoRASupervisedTTTConfig(**cfg_dict))
        diff = float(np.max(np.abs(w_alt - w_ref)))
        assert diff > 1e-6, f"Track 2B OFAT parameter {param_name!r} had no measurable effect (diff={diff})"


def test_track2a_and_2b_numerical_extremes_and_steps_zero() -> None:
    rng = np.random.default_rng(31)
    n = 16
    x_ext = rng.uniform(-1e4, 1e4, size=(n, 4)).astype(np.float32)
    y_ext = rng.uniform(-1e3, 1e3, size=(n, 3)).astype(np.float32)
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
    ew = np.array([1e-9 if i % 2 == 0 else 1e9 for i in range(n)], dtype=np.float32)
    graph_ext = GhostGraph(
        world_id="extreme_world",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("ext",),
        adjacency_indices=edges,
        edge_weights=ew,
        null_baseline_mean=0.0,
        null_baseline_std=1.0,
        calibrated_alignment_score=1.0,
    )

    # Extreme inputs +-1e4 and edge weights 1e-9..1e9 remain finite and frozen-safe.
    m2a = _make_small_lora_model(seed=31)
    r2a = sculpt_lora_from_ghost(
        m2a, x_ext, graph_ext, LoRASculptTTTConfig(steps=5, lr=1e-3, eval_steps=(0, 5))
    )
    assert r2a.all_finite is True
    assert r2a.frozen_non_lora_max_abs_diff == 0.0

    m2b = _make_small_lora_model(seed=32)

    def _mse(m: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(m(xb), yb)

    r2b = adapt_lora_supervised_ttt(
        m2b, x_ext, y_ext, _mse, LoRASupervisedTTTConfig(steps=5, lr=1e-3, batch_size=8, eval_steps=(0, 5))
    )
    assert r2b.all_finite is True
    assert r2b.frozen_non_lora_max_abs_diff == 0.0

    # Intentional huge weights causing overflow: zero crash, honest all_finite == False.
    m_ovf = _make_small_lora_model(seed=33)
    w_huge = np.full(m_ovf.trunk.build_manifest().total_params, 1e20, dtype=np.float32)
    m_ovf.unpack_trunk_weights(w_huge)
    r_ovf_2a = sculpt_lora_from_ghost(
        m_ovf, x_ext, graph_ext, LoRASculptTTTConfig(steps=3, eval_steps=(0, 3))
    )
    assert r_ovf_2a.all_finite is False
    assert r_ovf_2a.frozen_non_lora_max_abs_diff == 0.0

    m_ovf_2b = _make_small_lora_model(seed=34)
    m_ovf_2b.unpack_trunk_weights(w_huge)
    r_ovf_2b = adapt_lora_supervised_ttt(
        m_ovf_2b, x_ext, y_ext, _mse, LoRASupervisedTTTConfig(steps=3, eval_steps=(0, 3))
    )
    assert r_ovf_2b.all_finite is False
    assert r_ovf_2b.frozen_non_lora_max_abs_diff == 0.0

    # steps=0 returns exact zero delta_weight_l2 and records step 0.
    m0 = _make_small_lora_model(seed=35)
    w_before = m0.pack_trunk_weights().copy()
    r0_2a = sculpt_lora_from_ghost(
        m0, x_ext, graph_ext, LoRASculptTTTConfig(steps=0, eval_steps=(0, 5))
    )
    assert r0_2a.all_finite is True
    assert r0_2a.delta_weight_l2 == 0.0
    assert len(r0_2a.trajectory) == 1 and r0_2a.trajectory[0]["step"] == 0
    assert np.array_equal(m0.pack_trunk_weights(), w_before)

    r0_2b = adapt_lora_supervised_ttt(
        m0, x_ext, y_ext, _mse, LoRASupervisedTTTConfig(steps=0, eval_steps=(0, 5))
    )
    assert r0_2b.all_finite is True
    assert r0_2b.delta_weight_l2 == 0.0
    assert len(r0_2b.trajectory) == 1 and r0_2b.trajectory[0]["step"] == 0
    assert np.array_equal(m0.pack_trunk_weights(), w_before)


def test_step_callback_rng_and_mode_isolation() -> None:
    x_g, graph = _make_synthetic_ghost_and_inputs(n_anchors=16, input_dim=4, seed=41)
    y_g = np.random.default_rng(42).standard_normal((16, 3)).astype(np.float32)

    def _noisy_callback(step: int, m: LoRATrunkModel) -> dict[str, Any]:
        # Perturb global torch RNG and flip module training mode inside callback.
        _ = torch.randn(32)
        m.train()
        return {"cb_step": int(step)}

    # Track 2A isolation
    m_a1 = _make_small_lora_model(seed=41)
    m_a2 = copy.deepcopy(m_a1)
    cfg2a = LoRASculptTTTConfig(steps=6, lr=3e-3, eval_steps=(0, 3, 6))
    sculpt_lora_from_ghost(m_a1, x_g, graph, cfg2a, step_callback=None)
    sculpt_lora_from_ghost(m_a2, x_g, graph, cfg2a, step_callback=_noisy_callback)
    assert np.array_equal(m_a1.pack_trunk_weights(), m_a2.pack_trunk_weights())

    # Track 2B isolation
    def _mse(m: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(m(xb), yb)

    m_b1 = _make_small_lora_model(seed=42)
    m_b2 = copy.deepcopy(m_b1)
    cfg2b = LoRASupervisedTTTConfig(steps=6, lr=3e-3, batch_size=8, eval_steps=(0, 3, 6), seed=7)
    adapt_lora_supervised_ttt(m_b1, x_g, y_g, _mse, cfg2b, step_callback=None)
    adapt_lora_supervised_ttt(m_b2, x_g, y_g, _mse, cfg2b, step_callback=_noisy_callback)
    assert np.array_equal(m_b1.pack_trunk_weights(), m_b2.pack_trunk_weights())


# ---------------------------------------------------------------------------
# 5. exp13_u35a_pilot.py Contract, Path Guard & Gate Tests (U35A-G1..G5)
# ---------------------------------------------------------------------------


def _make_all_pass_u35a_gate_inputs() -> dict[str, Any]:
    universes = ("pendulum", "maze", "modular", "dyck")
    inits = (
        "reflow_4step_matched",
        "reflow_1step_matched",
        "matched_l2_random",
        "rewired_deg",
        "zero_init",
    )
    free_solo = {
        u: {"mean_direct_metric": 0.90, "any_collapsed": False} for u in universes
    }
    anch_solo = {
        u: {"mean_direct_metric": 0.88, "any_collapsed": False} for u in universes
    }
    part1_free = {
        "solo_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "all_oracle_gt_random": True,
            "per_universe": free_solo,
        },
        "interpolation": {"all_finite": True},
        "wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True},
            "causal_evaluation": {
                "all_finite": True,
                "four_universe_means": {"matched_direct": -0.25},
                "direct_win_counts": {
                    "matched_gt_random_init": 1,
                    "matched_gt_swapped": 1,
                    "matched_gt_rewired_deg": 1,
                    "matched_gt_rewired_er": 1,
                },
            },
            "reflow": {
                "all_steps_finite": True,
                "student_checkpoint_roundtrip": {"exact_roundtrip": True},
            },
        },
    }
    part1_anchored = {
        "solo_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "all_oracle_gt_random": True,
            "per_universe": anch_solo,
        },
        "interpolation": {"all_finite": True},
        "wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True},
            "causal_evaluation": {
                "all_finite": True,
                "four_universe_means": {"matched_direct": 0.45},
                "direct_win_counts": {
                    "matched_gt_random_init": 4,
                    "matched_gt_swapped": 3,
                    "matched_gt_rewired_deg": 4,
                    "matched_gt_rewired_er": 3,
                },
            },
            "reflow": {
                "all_steps_finite": True,
                "student_checkpoint_roundtrip": {"exact_roundtrip": True},
            },
        },
    }
    t2a = {}
    t2b = {}
    for u in universes:
        t2a[u] = {
            "inits": {
                name: {
                    "all_finite": True,
                    "max_frozen_non_lora_diff": 0.0,
                    "all_head_fingerprints_unchanged": True,
                    "trajectory_mean": [{"step": 0, "is_collapsed_any": False}],
                }
                for name in inits
            },
            "reflow_4step_step0_direct": 0.40,
            "reflow_4step_final_direct": 0.42,
            "reflow_4step_step0_probe": 0.50,
            "reflow_4step_final_probe": 0.52,
            "matched_l2_random_final_direct": 0.10,
            "matched_l2_random_final_probe": 0.20,
            "rewired_deg_final_direct": 0.15,
            "rewired_deg_final_probe": 0.25,
        }
        t2b[u] = {
            "inits": {
                name: {
                    "all_finite": True,
                    "max_frozen_non_lora_diff": 0.0,
                    "all_head_fingerprints_unchanged": True,
                }
                for name in inits
            },
            "summary_deltas": {
                "reflow4_gain_step0_to_final": 0.20,
                "reflow1_gain_step0_to_final": 0.18,
                "mid_reflow4_minus_matched_l2_random": 0.12,
                "mid_reflow4_minus_rewired_deg": 0.10,
                "final_reflow4_minus_matched_l2_random": 0.08,
                "final_reflow4_minus_rewired_deg": 0.07,
                "mid_reflow1_minus_matched_l2_random": 0.09,
                "mid_reflow1_minus_rewired_deg": 0.08,
                "final_reflow1_minus_matched_l2_random": 0.05,
                "final_reflow1_minus_rewired_deg": 0.04,
            },
        }
    return {
        "ast_check": {"bare_assert_count": 0, "inv1_violations": [], "inv1_pass": True, "pass": True},
        "part1_free": part1_free,
        "part1_anchored": part1_anchored,
        "part2_rocket": {
            "track2a_labelless_sculpt": t2a,
            "track2b_supervised_ttt": t2b,
        },
    }


def test_exp13_path_guard_and_u35a_gates() -> None:
    mod = _load_exp13_module()
    assert mod._run_ast_self_check()["pass"] is True

    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(Path("artifacts/exp13_u35a_pilot"))
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir("/tmp/nested/artifacts/run1")
    assert mod.validate_output_dir(
        Path("artifacts/exp13_u35a_pilot"), allow_artifacts_output=True
    ) == Path("artifacts/exp13_u35a_pilot")
    assert mod.validate_output_dir("/tmp/exp13_u35a_pilot") == Path("/tmp/exp13_u35a_pilot")

    # All-PASS baseline
    base = _make_all_pass_u35a_gate_inputs()
    res_pass = mod.evaluate_u35a_gates(**base)
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["n_passed"] == 5
    assert all(v == "PASS" for v in res_pass["gates"].values())

    # Single-factor negative tests across every gate U35A-G1..G5
    mutations: list[tuple[str, Any]] = [
        ("U35A-G1", lambda d: d["ast_check"].__setitem__("bare_assert_count", 1)),
        ("U35A-G1", lambda d: d["part1_anchored"]["solo_summary"].__setitem__("all_frozen_exact", False)),
        ("U35A-G1", lambda d: d["part1_anchored"]["wd_reflow"]["teacher_checkpoint_roundtrip"].__setitem__("exact_roundtrip", False)),
        ("U35A-G1", lambda d: d["part2_rocket"]["track2b_supervised_ttt"]["modular"]["inits"]["reflow_4step_matched"].__setitem__("max_frozen_non_lora_diff", 1e-6)),
        ("U35A-G2", lambda d: d["part1_anchored"]["solo_summary"]["per_universe"]["modular"].__setitem__("mean_direct_metric", 0.70)),
        ("U35A-G2", lambda d: d["part1_anchored"]["solo_summary"]["per_universe"]["dyck"].__setitem__("any_collapsed", True)),
        ("U35A-G3", lambda d: d["part1_anchored"]["wd_reflow"]["causal_evaluation"]["four_universe_means"].__setitem__("matched_direct", -0.15)),
        ("U35A-G3", lambda d: d["part1_anchored"]["wd_reflow"]["causal_evaluation"]["direct_win_counts"].__setitem__("matched_gt_swapped", 2)),
        ("U35A-G4", lambda d: d["part2_rocket"]["track2a_labelless_sculpt"]["pendulum"]["inits"]["reflow_4step_matched"]["trajectory_mean"][0].__setitem__("is_collapsed_any", True)),
        (
            "U35A-G4",
            lambda d: [
                (
                    d["part2_rocket"]["track2a_labelless_sculpt"][u].__setitem__("reflow_4step_final_direct", 0.0),
                    d["part2_rocket"]["track2a_labelless_sculpt"][u].__setitem__("reflow_4step_final_probe", 0.0),
                )
                for u in ("pendulum", "maze", "modular")
            ],
        ),
        (
            "U35A-G5",
            lambda d: d["part2_rocket"]["track2b_supervised_ttt"]["modular"]["summary_deltas"].update(
                {"reflow4_gain_step0_to_final": 0.0, "reflow1_gain_step0_to_final": -0.01}
            ),
        ),
        (
            "U35A-G5",
            lambda d: [
                d["part2_rocket"]["track2b_supervised_ttt"][u]["summary_deltas"].update(
                    {
                        "mid_reflow4_minus_matched_l2_random": -0.1,
                        "final_reflow4_minus_matched_l2_random": -0.1,
                        "mid_reflow1_minus_matched_l2_random": -0.1,
                        "final_reflow1_minus_matched_l2_random": -0.1,
                    }
                )
                for u in ("pendulum", "maze")
            ],
        ),
    ]
    for target_gate, mutate_fn in mutations:
        mutated = copy.deepcopy(base)
        mutate_fn(mutated)
        res = mod.evaluate_u35a_gates(**mutated)
        assert res["gates"][target_gate] == "FAIL", f"{target_gate} unexpectedly passed"
        assert res["n_passed"] == 4
        assert res["overall_status"] == "PARTIAL"

    # All-FAIL scenario
    all_bad = copy.deepcopy(base)
    all_bad["ast_check"]["bare_assert_count"] = 2
    all_bad["part1_anchored"]["solo_summary"]["per_universe"]["modular"]["mean_direct_metric"] = 0.1
    all_bad["part1_anchored"]["wd_reflow"]["causal_evaluation"]["four_universe_means"]["matched_direct"] = -0.5
    all_bad["part2_rocket"]["track2a_labelless_sculpt"]["pendulum"]["inits"]["reflow_4step_matched"]["all_finite"] = False
    all_bad["part2_rocket"]["track2b_supervised_ttt"]["dyck"]["summary_deltas"]["reflow4_gain_step0_to_final"] = -0.1
    all_bad["part2_rocket"]["track2b_supervised_ttt"]["dyck"]["summary_deltas"]["reflow1_gain_step0_to_final"] = -0.1
    res_fail = mod.evaluate_u35a_gates(**all_bad)
    assert res_fail["n_passed"] == 0
    assert res_fail["overall_status"] == "FAIL"


@pytest.mark.slow
def test_exp13_u35a_pilot_quick_cli_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp13_quick"
    cmd = [
        sys.executable,
        str(EXP13_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"exp13 --quick failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    raw = summary_path.read_text(encoding="utf-8")
    summary = json.loads(raw, parse_constant=_reject_json_constant)

    assert summary["schema_version"] == "exp13_u35a_pilot.v1"
    assert summary["mode"] == "quick"
    assert summary["trainable_param_count"] == 50_176
    assert summary["n_layer_groups"] == 13
    assert summary["ast_self_check"]["pass"] is True

    # Validate Part 0, Part 1, Part 2, and Gate structure
    assert "part0_scale_diagnostic" in summary
    assert summary["part0_scale_diagnostic"]["selected_scale"] in (1.0, 2.0)

    p1 = summary["part1_free_vs_anchored"]
    for mode in ("free_head", "anchored_head"):
        assert mode in p1
        assert p1[mode]["solo_summary"]["all_finite"] is True
        assert p1[mode]["wd_reflow"]["teacher_checkpoint_roundtrip"]["exact_roundtrip"] is True
        assert p1[mode]["wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["exact_roundtrip"] is True
        assert "probe_metric" in p1[mode]["wd_reflow"]["causal_evaluation"]["per_universe"]["pendulum"]["conditions"]["matched"]
        assert "direct_metric" in p1[mode]["wd_reflow"]["causal_evaluation"]["per_universe"]["pendulum"]["conditions"]["matched"]

    assert p1["anchored_head"]["solo_summary"]["all_frozen_exact"] is True

    p2 = summary["part2_rocket_poc"]
    for u in ("pendulum", "maze", "modular", "dyck"):
        for init_name in (
            "reflow_4step_matched",
            "reflow_1step_matched",
            "matched_l2_random",
            "rewired_deg",
            "zero_init",
        ):
            r2a = p2["track2a_labelless_sculpt"][u]["inits"][init_name]
            r2b = p2["track2b_supervised_ttt"][u]["inits"][init_name]
            assert r2a["max_frozen_non_lora_diff"] == 0.0
            assert r2b["max_frozen_non_lora_diff"] == 0.0
            assert r2a["all_head_fingerprints_unchanged"] is True
            assert r2b["all_head_fingerprints_unchanged"] is True

    gates = summary["gate_evaluation"]["gates"]
    assert set(gates.keys()) == {"U35A-G1", "U35A-G2", "U35A-G3", "U35A-G4", "U35A-G5"}
    assert all(v in ("PASS", "FAIL") for v in gates.values())
    assert summary["gate_evaluation"]["overall_status"] in ("PASS", "PARTIAL", "FAIL")


# ---------------------------------------------------------------------------
# 6. Batch U3.5-A.2 Tests: latent_anchor_weight & exp13_u35a2_resolution.py
# ---------------------------------------------------------------------------

EXP13_A2_SCRIPT = REPO_ROOT / "experiments" / "exp13_u35a2_resolution.py"


def _load_exp13_a2_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_exp13_u35a2_resolution_mod", str(EXP13_A2_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_track2a_latent_anchor_zero_bit_identical() -> None:
    x_g, graph = _make_synthetic_ghost_and_inputs(n_anchors=16, input_dim=4, seed=101)
    m_default = _make_small_lora_model(seed=101, init_lora_scale=0.1)
    m_explicit_zero = copy.deepcopy(m_default)

    cfg_default = LoRASculptTTTConfig(steps=8, lr=3e-3, eval_steps=(0, 4, 8))
    cfg_zero = LoRASculptTTTConfig(
        steps=8, lr=3e-3, eval_steps=(0, 4, 8), latent_anchor_weight=0.0
    )
    assert cfg_default.latent_anchor_weight == 0.0
    assert cfg_default.to_dict()["latent_anchor_weight"] == 0.0

    r_def = sculpt_lora_from_ghost(m_default, x_g, graph, cfg_default)
    r_zero = sculpt_lora_from_ghost(m_explicit_zero, x_g, graph, cfg_zero)

    assert r_def.all_finite is True and r_zero.all_finite is True
    assert r_def.frozen_non_lora_max_abs_diff == 0.0
    assert r_zero.frozen_non_lora_max_abs_diff == 0.0
    assert r_def.initial_anchor_loss == 0.0 and r_def.final_anchor_loss == 0.0
    assert r_zero.initial_anchor_loss == 0.0 and r_zero.final_anchor_loss == 0.0
    assert r_def.initial_loss == r_zero.initial_loss
    assert r_def.final_loss == r_zero.final_loss
    assert np.array_equal(m_default.pack_trunk_weights(), m_explicit_zero.pack_trunk_weights())
    assert all(row["anchor_loss"] == 0.0 for row in r_def.trajectory)
    res_dict = r_def.to_dict()
    assert res_dict["initial_anchor_loss"] == 0.0
    assert res_dict["final_anchor_loss"] == 0.0


def test_track2a_latent_anchor_ofat_reduces_drift() -> None:
    x_g, graph = _make_synthetic_ghost_and_inputs(n_anchors=20, input_dim=4, seed=102)
    base_model = _make_small_lora_model(seed=102, init_lora_scale=0.1)
    base_w = base_model.pack_trunk_weights().copy()

    def _latent_matrix(m: LoRATrunkModel) -> np.ndarray:
        m.eval()
        with torch.no_grad():
            _, feats = m.forward_with_features(torch.from_numpy(x_g))
        return feats["latent"].detach().cpu().numpy().astype(np.float64)

    z_init = _latent_matrix(base_model)

    m0 = copy.deepcopy(base_model)
    m0.unpack_trunk_weights(base_w)
    r0 = sculpt_lora_from_ghost(
        m0,
        x_g,
        graph,
        LoRASculptTTTConfig(steps=12, lr=5e-3, latent_anchor_weight=0.0, eval_steps=(0, 6, 12)),
    )
    z0_final = _latent_matrix(m0)
    drift_0 = float(np.linalg.norm(z0_final - z_init))

    m_anc = copy.deepcopy(base_model)
    m_anc.unpack_trunk_weights(base_w)
    r_anc = sculpt_lora_from_ghost(
        m_anc,
        x_g,
        graph,
        LoRASculptTTTConfig(steps=12, lr=5e-3, latent_anchor_weight=2.0, eval_steps=(0, 6, 12)),
    )
    z_anc_final = _latent_matrix(m_anc)
    drift_anc = float(np.linalg.norm(z_anc_final - z_init))

    assert r0.all_finite is True and r_anc.all_finite is True
    assert r_anc.frozen_non_lora_max_abs_diff == 0.0
    assert r_anc.delta_weight_l2 > 0.0
    assert r_anc.initial_anchor_loss == pytest.approx(0.0, abs=1e-12)
    assert r_anc.final_anchor_loss > 0.0
    assert drift_anc < drift_0, f"Expected anchor drift {drift_anc} < baseline drift {drift_0}"
    weight_diff = float(np.max(np.abs(m_anc.pack_trunk_weights() - m0.pack_trunk_weights())))
    assert weight_diff > 1e-5


def test_track2a_latent_anchor_validation_and_extremes() -> None:
    for bad_val in (-0.1, float("nan"), float("inf"), -float("inf"), True, False, "0.5"):
        with pytest.raises(ValueError):
            LoRASculptTTTConfig(latent_anchor_weight=bad_val)  # type: ignore[arg-type]

    rng = np.random.default_rng(103)
    n = 16
    x_ext = rng.uniform(-1e3, 1e3, size=(n, 4)).astype(np.float32)
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
    ew = np.ones(n, dtype=np.float32)
    graph_ext = GhostGraph(
        world_id="extreme_anchor_world",
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("ext",),
        adjacency_indices=edges,
        edge_weights=ew,
        null_baseline_mean=0.0,
        null_baseline_std=1.0,
        calibrated_alignment_score=1.0,
    )

    m_ext = _make_small_lora_model(seed=103)
    r_ext = sculpt_lora_from_ghost(
        m_ext,
        x_ext,
        graph_ext,
        LoRASculptTTTConfig(steps=6, lr=1e-3, latent_anchor_weight=1.0, eval_steps=(0, 6)),
    )
    assert r_ext.all_finite is True
    assert r_ext.frozen_non_lora_max_abs_diff == 0.0

    # Overflowing initial weights -> non-finite z0 handled cleanly without crashing
    m_ovf = _make_small_lora_model(seed=104)
    w_huge = np.full(m_ovf.trunk.build_manifest().total_params, 1e20, dtype=np.float32)
    m_ovf.unpack_trunk_weights(w_huge)
    r_ovf = sculpt_lora_from_ghost(
        m_ovf,
        x_ext,
        graph_ext,
        LoRASculptTTTConfig(steps=3, lr=1e-3, latent_anchor_weight=1.0, eval_steps=(0, 3)),
    )
    assert r_ovf.all_finite is False
    assert r_ovf.frozen_non_lora_max_abs_diff == 0.0


def _make_all_pass_u35a2_gate_inputs() -> dict[str, Any]:
    universes = ("pendulum", "maze", "modular", "dyck")
    inits = (
        "reflow_4step_matched",
        "reflow_1step_matched",
        "matched_l2_random",
        "rewired_deg",
        "zero_init",
    )
    free_solo = {
        u: {"mean_direct_metric": 0.92, "any_collapsed": False, "mean_f_top5": 0.72}
        for u in universes
    }
    anch_solo = {
        u: {"mean_direct_metric": 0.90, "any_collapsed": False, "mean_f_top5": 0.65}
        for u in universes
    }
    part_a_free = {
        "solo_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "all_oracle_gt_random": True,
            "per_universe": free_solo,
        },
        "interpolation": {"all_finite": True},
        "wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True},
            "causal_evaluation": {
                "all_finite": True,
                "four_universe_means": {"matched_direct": -0.25},
                "direct_win_counts": {
                    "matched_gt_random_init": 1,
                    "matched_gt_swapped": 1,
                    "matched_gt_rewired_deg": 1,
                    "matched_gt_rewired_er": 1,
                    "total_wins": 4,
                },
                "per_universe": {
                    "modular": {
                        "conditions": {
                            "matched": {
                                "direct_metric": {"mean": 0.02},
                                "probe_metric": {"mean": 0.05},
                            }
                        }
                    }
                },
            },
            "reflow": {
                "all_steps_finite": True,
                "student_checkpoint_roundtrip": {"exact_roundtrip": True},
            },
        },
    }
    part_a_anchored = {
        "solo_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "all_oracle_gt_random": True,
            "per_universe": anch_solo,
        },
        "interpolation": {"all_finite": True},
        "wd_reflow": {
            "teacher_checkpoint_roundtrip": {"exact_roundtrip": True},
            "causal_evaluation": {
                "all_finite": True,
                "four_universe_means": {"matched_direct": 0.45},
                "direct_win_counts": {
                    "matched_gt_random_init": 4,
                    "matched_gt_swapped": 3,
                    "matched_gt_rewired_deg": 4,
                    "matched_gt_rewired_er": 3,
                    "total_wins": 14,
                },
                "per_universe": {
                    "modular": {
                        "conditions": {
                            "matched": {
                                "direct_metric": {"mean": 0.12},
                                "probe_metric": {"mean": 0.25},
                            }
                        }
                    }
                },
            },
            "reflow": {
                "all_steps_finite": True,
                "student_checkpoint_roundtrip": {"exact_roundtrip": True},
            },
        },
    }
    sweep_map = {
        "0.00": {
            "latent_anchor_weight": 0.0,
            "regression_mean_direct_drop": 0.28,
            "four_universe_mean_direct_delta": -0.14,
            "four_universe_mean_probe_delta": 0.08,
            "four_universe_mean_latent_drift_rms": 0.65,
            "all_finite": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_head_fingerprints_unchanged": True,
            "any_collapsed": False,
            "per_universe": {
                u: {
                    "step0_direct": 0.50,
                    "final_direct": 0.22 if u in ("pendulum", "maze") else 0.50,
                    "direct_delta": -0.28 if u in ("pendulum", "maze") else 0.0,
                    "step0_probe": 0.20,
                    "final_probe": 0.48 if u == "dyck" else 0.20,
                    "probe_delta": 0.28 if u == "dyck" else 0.0,
                }
                for u in universes
            },
        },
        "0.50": {
            "latent_anchor_weight": 0.5,
            "regression_mean_direct_drop": 0.06,
            "four_universe_mean_direct_delta": -0.02,
            "four_universe_mean_probe_delta": 0.06,
            "four_universe_mean_latent_drift_rms": 0.18,
            "all_finite": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_head_fingerprints_unchanged": True,
            "any_collapsed": False,
            "per_universe": {
                u: {
                    "step0_direct": 0.50,
                    "final_direct": 0.44 if u in ("pendulum", "maze") else 0.52,
                    "direct_delta": -0.06 if u in ("pendulum", "maze") else 0.02,
                    "step0_probe": 0.20,
                    "final_probe": 0.40 if u == "dyck" else 0.21,
                    "probe_delta": 0.20 if u == "dyck" else 0.01,
                }
                for u in universes
            },
        },
    }
    five_init_2a = {
        u: {
            "inits": {
                name: {
                    "all_finite": True,
                    "max_frozen_non_lora_diff": 0.0,
                    "all_head_fingerprints_unchanged": True,
                }
                for name in inits
            }
        }
        for u in universes
    }
    t2b_per_u = {
        u: {
            "inits": {
                name: {
                    "all_finite": True,
                    "max_frozen_non_lora_diff": 0.0,
                    "all_head_fingerprints_unchanged": True,
                }
                for name in inits
            },
            "summary_deltas": {
                "reflow4_gain_step0_to_final": 0.20,
                "reflow1_gain_step0_to_final": 0.15,
                "mid_reflow4_minus_matched_l2_random": 0.10,
                "mid_reflow4_minus_rewired_deg": 0.08,
                "final_reflow4_minus_matched_l2_random": 0.09,
                "final_reflow4_minus_rewired_deg": 0.07,
                "mid_reflow1_minus_matched_l2_random": 0.07,
                "mid_reflow1_minus_rewired_deg": 0.06,
                "final_reflow1_minus_matched_l2_random": 0.05,
                "final_reflow1_minus_rewired_deg": 0.04,
            },
        }
        for u in universes
    }
    return {
        "ast_check": {"bare_assert_count": 0, "inv1_violations": [], "inv1_pass": True, "pass": True},
        "part_a_free": part_a_free,
        "part_a_anchored": part_a_anchored,
        "part_b_track2a": {
            "selected_latent_anchor_weight": 0.5,
            "ofat_sweep_by_weight": sweep_map,
            "five_init_at_selected": five_init_2a,
        },
        "part_c_track2b": {"per_universe": t2b_per_u},
    }


def test_exp13_u35a2_ast_shape_ratio_path_guard_and_gates() -> None:
    # AST static checks on exp13_u35a2_resolution.py
    src = EXP13_A2_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP13_A2_SCRIPT))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"exp13_u35a2_resolution.py has bare assert(s) at {bare_asserts}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "pickle"
        elif isinstance(node, ast.Attribute) and node.attr in ("load", "save"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.{node.attr} in {EXP13_A2_SCRIPT.name}")

    mod = _load_exp13_a2_module()
    assert mod._run_ast_self_check()["pass"] is True

    # Domain-agnostic shape-ratio scale rule
    assert mod.compute_shape_ratio_anchored_scale(3, 32) == 1.0
    assert mod.compute_shape_ratio_anchored_scale(8, 32) == 1.0
    assert mod.compute_shape_ratio_anchored_scale(24, 32) == 1.0
    assert mod.compute_shape_ratio_anchored_scale(32, 32) == 1.0
    assert mod.compute_shape_ratio_anchored_scale(33, 32) == 2.0
    assert mod.compute_shape_ratio_anchored_scale(59, 32) == 2.0
    for bad_pair in ((0, 32), (32, 0), (-1, 32), (True, 32), (32, False)):
        with pytest.raises(ValueError):
            mod.compute_shape_ratio_anchored_scale(*bad_pair)

    # Path guard
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(Path("artifacts/exp13_u35a2_resolution"))
    assert mod.validate_output_dir(
        Path("artifacts/exp13_u35a2_resolution"), allow_artifacts_output=True
    ) == Path("artifacts/exp13_u35a2_resolution")
    assert mod.validate_output_dir("/tmp/exp13_u35a2_resolution") == Path(
        "/tmp/exp13_u35a2_resolution"
    )

    # All-PASS baseline
    base = _make_all_pass_u35a2_gate_inputs()
    sel_w, _ = mod.select_best_latent_anchor_weight(
        base["part_b_track2a"]["ofat_sweep_by_weight"], (0.0, 0.5)
    )
    assert sel_w == 0.5

    res_pass = mod.evaluate_u35a2_gates(**base)
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["n_passed"] == 5
    assert all(v == "PASS" for v in res_pass["gates"].values())

    # Single-factor negative tests across every gate U35A2-G1..G5
    mutations: list[tuple[str, Any]] = [
        ("U35A2-G1", lambda d: d["ast_check"].__setitem__("bare_assert_count", 1)),
        ("U35A2-G1", lambda d: d["part_a_anchored"]["solo_summary"].__setitem__("all_oracle_gt_random", False)),
        ("U35A2-G1", lambda d: d["part_b_track2a"]["ofat_sweep_by_weight"]["0.00"].__setitem__("max_frozen_non_lora_diff", 1e-5)),
        ("U35A2-G1", lambda d: d["part_c_track2b"]["per_universe"]["modular"]["inits"]["reflow_4step_matched"].__setitem__("max_frozen_non_lora_diff", 1e-5)),
        ("U35A2-G2", lambda d: d["part_a_anchored"]["solo_summary"]["per_universe"]["modular"].__setitem__("mean_direct_metric", 0.80)),
        ("U35A2-G2", lambda d: d["part_a_anchored"]["solo_summary"]["per_universe"]["modular"].__setitem__("mean_f_top5", 0.40)),
        ("U35A2-G3", lambda d: d["part_a_anchored"]["wd_reflow"]["causal_evaluation"]["four_universe_means"].__setitem__("matched_direct", -0.15)),
        ("U35A2-G3", lambda d: d["part_a_anchored"]["wd_reflow"]["causal_evaluation"]["direct_win_counts"].__setitem__("matched_gt_swapped", 2)),
        ("U35A2-G4", lambda d: d["part_b_track2a"]["ofat_sweep_by_weight"]["0.50"].__setitem__("regression_mean_direct_drop", 0.20)),
        ("U35A2-G4", lambda d: d["part_b_track2a"]["ofat_sweep_by_weight"]["0.50"]["per_universe"]["dyck"].__setitem__("final_probe", 0.18)),
        (
            "U35A2-G5",
            lambda d: d["part_c_track2b"]["per_universe"]["dyck"]["summary_deltas"].update(
                {"reflow4_gain_step0_to_final": 0.02, "reflow1_gain_step0_to_final": 0.01}
            ),
        ),
        (
            "U35A2-G5",
            lambda d: d["part_c_track2b"]["per_universe"]["modular"]["summary_deltas"].update(
                {
                    "reflow4_gain_step0_to_final": 0.01,
                    "reflow1_gain_step0_to_final": 0.01,
                    "mid_reflow4_minus_matched_l2_random": 0.005,
                    "final_reflow4_minus_matched_l2_random": 0.005,
                    "mid_reflow1_minus_matched_l2_random": 0.005,
                    "final_reflow1_minus_matched_l2_random": 0.005,
                }
            ),
        ),
    ]
    for target_gate, mutate_fn in mutations:
        mutated = copy.deepcopy(base)
        mutate_fn(mutated)
        res = mod.evaluate_u35a2_gates(**mutated)
        assert res["gates"][target_gate] == "FAIL", f"{target_gate} unexpectedly passed"
        assert res["n_passed"] == 4
        assert res["overall_status"] == "PARTIAL"


@pytest.mark.slow
def test_exp13_u35a2_resolution_quick_cli_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp13_a2_quick"
    cmd = [
        sys.executable,
        str(EXP13_A2_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"exp13_u35a2_resolution --quick failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )

    assert summary["schema_version"] == "exp13_u35a2_resolution.v1"
    assert summary["mode"] == "quick"
    assert summary["trainable_param_count"] == 50_176
    assert summary["n_layer_groups"] == 13
    assert summary["ast_self_check"]["pass"] is True
    assert summary["shape_ratio_scale_table"]["modular"]["anchored_scale"] == 2.0
    assert summary["shape_ratio_scale_table"]["pendulum"]["anchored_scale"] == 1.0
    assert summary["shape_ratio_scale_table"]["maze"]["anchored_scale"] == 1.0
    assert summary["shape_ratio_scale_table"]["dyck"]["anchored_scale"] == 1.0

    pa = summary["part_a_shape_ratio_anchored"]
    for mode in ("free_head", "anchored_head"):
        assert pa[mode]["solo_summary"]["all_finite"] is True
        assert pa[mode]["wd_reflow"]["teacher_checkpoint_roundtrip"]["exact_roundtrip"] is True
        assert pa[mode]["wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["exact_roundtrip"] is True
    assert pa["anchored_head"]["solo_summary"]["all_frozen_exact"] is True

    pb = summary["part_b_track2a_latent_anchor"]
    assert pb["selected_latent_anchor_weight"] > 0.0
    for wk_entry in pb["ofat_sweep_by_weight"].values():
        assert wk_entry["max_frozen_non_lora_diff"] == 0.0
        assert wk_entry["all_head_fingerprints_unchanged"] is True

    pc = summary["part_c_track2b_rocket"]["per_universe"]
    for u in ("pendulum", "maze", "modular", "dyck"):
        for init_name in (
            "reflow_4step_matched",
            "reflow_1step_matched",
            "matched_l2_random",
            "rewired_deg",
            "zero_init",
        ):
            assert pb["five_init_at_selected"][u]["inits"][init_name]["max_frozen_non_lora_diff"] == 0.0
            assert pc[u]["inits"][init_name]["max_frozen_non_lora_diff"] == 0.0

    gates = summary["gate_evaluation"]["gates"]
    assert set(gates.keys()) == {"U35A2-G1", "U35A2-G2", "U35A2-G3", "U35A2-G4", "U35A2-G5"}
    assert all(v in ("PASS", "FAIL") for v in gates.values())
    assert summary["gate_evaluation"]["overall_status"] in ("PASS", "PARTIAL", "FAIL")


# ---------------------------------------------------------------------------
# 7. Batch U3.5-B Tests: build_frozen_anchored_output_head(..., basis="harmonic")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("latent_dim", "output_dim", "scale"),
    [(32, 3, 1.0), (32, 32, 1.5)],
)
def test_anchored_output_head_harmonic_le_latent_matches_qr(
    latent_dim: int, output_dim: int, scale: float
) -> None:
    h_qr = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=42,
        task_type="regression",
        use_target_norm=True,
        scale=scale,
        basis="qr",
    )
    h_harm = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=42,
        task_type="regression",
        use_target_norm=True,
        scale=scale,
        basis="harmonic",
    )
    w = h_harm.head.weight.detach().cpu().numpy().astype(np.float64)
    b = h_harm.head.bias.detach().cpu().numpy().astype(np.float64)
    assert w.shape == (output_dim, latent_dim)
    assert np.all(np.isfinite(w))
    assert torch.equal(h_harm.head.weight, h_qr.head.weight)
    assert output_head_fingerprint_sha256(h_harm) == output_head_fingerprint_sha256(h_qr)

    q = w / scale
    assert float(np.max(np.abs((q @ q.T) - np.eye(output_dim)))) < 1e-5
    assert np.allclose(np.linalg.norm(w, axis=1), scale, atol=1e-5)
    assert np.all(b == 0.0)
    assert h_harm.head.weight.requires_grad is False
    assert h_harm.head.bias.requires_grad is False
    assert h_harm.training is False


@pytest.mark.parametrize(
    ("latent_dim", "output_dim", "scale"),
    [
        (32, 59, 2.0),  # even lat, prime out
        (32, 60, 1.5),  # even lat, even out
        (31, 59, 2.0),  # odd lat (DC column), prime out
        (15, 24, 1.25), # odd lat (DC column), even out
    ],
)
def test_anchored_output_head_harmonic_gt_latent_exact_tight_frame_and_uniform_rows(
    latent_dim: int, output_dim: int, scale: float
) -> None:
    head = build_frozen_anchored_output_head(
        latent_dim,
        output_dim,
        seed=77,
        task_type="classification",
        use_target_norm=False,
        scale=scale,
        basis="harmonic",
    )
    w = head.head.weight.detach().cpu().numpy().astype(np.float64)
    b = head.head.bias.detach().cpu().numpy().astype(np.float64)
    assert w.shape == (output_dim, latent_dim)
    assert np.all(np.isfinite(w))

    factor = scale * np.sqrt(float(output_dim) / float(latent_dim))
    q = w / factor
    # 1. Exact column orthonormality Q^T Q = I_L
    col_gram_err = float(np.max(np.abs((q.T @ q) - np.eye(latent_dim))))
    assert col_gram_err < 1e-5

    # 2. Exact isotropic tight frame W^T W = scale^2 * (out/lat) * I_L
    expected_wtw = (scale ** 2) * (float(output_dim) / float(latent_dim)) * np.eye(latent_dim)
    wtw_err = float(np.max(np.abs((w.T @ w) - expected_wtw)))
    assert wtw_err < 1e-4

    # 3. Strictly uniform row L2 norm ||W_n||_2 == scale for EVERY individual class row n
    row_norms = np.linalg.norm(w, axis=1)
    assert np.allclose(row_norms, scale, atol=1e-5), (
        f"Expected uniform row L2 norm {scale}, got min={row_norms.min():.6f}, max={row_norms.max():.6f}"
    )

    assert np.all(b == 0.0)
    assert head.head.weight.requires_grad is False
    assert head.head.bias.requires_grad is False
    assert head.training is False


def test_anchored_output_head_harmonic_determinism_distinctness_and_validation() -> None:
    # Default basis="qr" is bit-identical to explicit basis="qr"
    h_def = build_frozen_anchored_output_head(
        32, 59, seed=19, task_type="classification", scale=2.0
    )
    h_qr = build_frozen_anchored_output_head(
        32, 59, seed=19, task_type="classification", scale=2.0, basis="qr"
    )
    assert torch.equal(h_def.head.weight, h_qr.head.weight)
    assert output_head_fingerprint_sha256(h_def) == output_head_fingerprint_sha256(h_qr)

    # Harmonic is deterministic and distinct from QR for out > lat
    torch.manual_seed(98765)
    expected_next = torch.rand(6)

    torch.manual_seed(98765)
    h_harm_a = build_frozen_anchored_output_head(
        32, 59, seed=19, task_type="classification", scale=2.0, basis="harmonic"
    )
    actual_next = torch.rand(6)
    assert torch.equal(expected_next, actual_next), "Global torch RNG perturbed by harmonic head!"

    h_harm_b = build_frozen_anchored_output_head(
        32, 59, seed=19, task_type="classification", scale=2.0, basis="harmonic"
    )
    assert torch.equal(h_harm_a.head.weight, h_harm_b.head.weight)
    assert output_head_fingerprint_sha256(h_harm_a) == output_head_fingerprint_sha256(h_harm_b)
    assert not torch.equal(h_harm_a.head.weight, h_qr.head.weight)
    assert output_head_fingerprint_sha256(h_harm_a) != output_head_fingerprint_sha256(h_qr)

    # Invalid basis values rejected with ValueError
    for bad_basis in ("fourier", "QR", "", "random", None, 123):
        with pytest.raises(ValueError, match="basis"):
            build_frozen_anchored_output_head(
                32, 59, seed=0, task_type="classification", basis=bad_basis  # type: ignore[arg-type]
            )
    # Negative seed still rejected for harmonic out > lat
    with pytest.raises(ValueError):
        build_frozen_anchored_output_head(
            32, 59, seed=-1, task_type="classification", basis="harmonic"
        )

