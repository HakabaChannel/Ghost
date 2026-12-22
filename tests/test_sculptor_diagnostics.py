"""Diagnostic, preset, collapse-risk warning, and full 12-param OFAT tests for sculptor.py (Task A-2)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.modular import ModOneHotMLPBody
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.types import AnchorSet, BodySpec, EmbeddingBundle, GhostGraph, LocalChart, ObservationView
from ghost.genesis import (
    GenesisConfig,
    GenesisResult,
    ghost_contrastive_loss,
    ghost_graph_to_tensors,
    sculpt_body_from_ghost,
)
from ghost.worlds.modular import ModularArithWorld


def _build_modular_fixture(
    p: int = 11,
    n_points: int = 48,
    seed: int = 505,
) -> tuple[ModularArithWorld, ObservationView, GhostGraph]:
    world = ModularArithWorld(p=p, operation="add")
    _, val_anchors = world.sample_split_anchors(train_fraction=0.5, seed=seed)
    sub_anchors = AnchorSet(world_id=world.world_id, anchor_ids=val_anchors.anchor_ids[:n_points])
    onehot_view = world.render_views(sub_anchors)["onehot"]
    gt_chart = world.ground_truth_chart(sub_anchors, k=6)
    chart_copy = LocalChart(
        source_id="gt_copy",
        layer_name=gt_chart.layer_name,
        anchor_ids=gt_chart.anchor_ids,
        k=gt_chart.k,
        neighbors=gt_chart.neighbors,
        weights=gt_chart.weights,
    )
    cons = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[gt_chart, chart_copy],
        min_agreement=0.67,
        mutual=False,
        n_permutations=10,
        seed=seed + 1,
    )
    assert cons.ghost is not None
    return world, onehot_view, cons.ghost


def _manual_weight_l2_norm(model: nn.Module) -> float:
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(torch.sum(param.detach().to(dtype=torch.float64) ** 2).item())
    return float(math.sqrt(sq_sum))


class _StochasticDropoutNet(nn.Module):
    """Minimal module using Dropout so config.seed drives actual RNG consumption during sculpting."""

    def __init__(self, in_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(p=0.5)
        self.head = nn.Linear(hidden_dim, 2)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        z = self.drop(torch.tanh(self.proj(x)))
        return self.head(z), {"latent": z}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class _StochasticDropoutBody(BaseBody):
    def __init__(self, in_dim: int, init_seed: int = 7) -> None:
        self._in_dim = int(in_dim)
        torch.manual_seed(init_seed)
        self._model = _StochasticDropoutNet(self._in_dim)

    @property
    def body_id(self) -> str:
        return "stochastic_dropout_body"

    @property
    def model(self) -> nn.Module:
        return self._model

    def spec(self) -> BodySpec:
        return BodySpec(
            body_id=self.body_id,
            architecture="stochastic_dropout_mlp",
            input_modality="onehot",
            input_shape=(self._in_dim,),
            layer_dims={"latent": 16},
            hyperparams={"dropout": 0.5},
        )

    def fit(self, train_view: ObservationView, targets: np.ndarray, seed: int) -> None:
        raise NotImplementedError

    def extract_embeddings(
        self, view: ObservationView, layers: Sequence[str]
    ) -> dict[str, EmbeddingBundle]:
        raise NotImplementedError

    def export_weights(self, path: str | Path) -> Path:
        raise NotImplementedError


def test_genesis_result_initial_components_and_weight_l2_norms() -> None:
    """Task A-2: GenesisResult records exact epoch-0 loss components and pre/post float64 L2 norms."""
    world, view, ghost = _build_modular_fixture()
    body = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=19)
    cfg = GenesisConfig(
        epochs=8,
        lr=3e-3,
        weight_decay=0.5,
        temperature=0.15,
        var_weight=1.0,
        var_target=0.5,
        cov_weight=0.2,
        soft_norm_c=0.5,
        seed=17,
    )

    expected_pre_l2 = _manual_weight_l2_norm(body.model)
    x_t = torch.from_numpy(np.array(view.data, dtype=np.float32, copy=True))
    adj_t, w_t = ghost_graph_to_tensors(ghost)
    body.model.train()
    with torch.no_grad():
        _, acts = body.model.forward_with_features(x_t)  # type: ignore[operator]
        _, expected_init_comps = ghost_contrastive_loss(
            acts["latent"],
            adj_t,
            w_t,
            temperature=cfg.temperature,
            var_weight=cfg.var_weight,
            var_target=cfg.var_target,
            cov_weight=cfg.cov_weight,
            soft_norm_c=cfg.soft_norm_c,
            return_components=True,
        )

    result = sculpt_body_from_ghost(body, view, ghost, "latent", cfg)
    expected_post_l2 = _manual_weight_l2_norm(body.model)

    assert isinstance(result, GenesisResult)
    assert result.pre_weight_l2_norm == pytest.approx(expected_pre_l2, abs=1e-12)
    assert result.post_weight_l2_norm == pytest.approx(expected_post_l2, abs=1e-12)
    assert result.pre_weight_l2_norm != result.post_weight_l2_norm
    assert result.initial_loss == pytest.approx(expected_init_comps["total_loss"], abs=1e-6)
    assert result.initial_contrastive_loss == pytest.approx(
        expected_init_comps["contrastive_loss"], abs=1e-6
    )
    assert result.initial_variance_loss == pytest.approx(
        expected_init_comps["variance_loss"], abs=1e-6
    )
    assert result.initial_covariance_loss == pytest.approx(
        expected_init_comps["covariance_loss"], abs=1e-6
    )
    assert result.initial_contrastive_loss != result.final_contrastive_loss

    as_dict = result.to_dict()
    for key in (
        "initial_contrastive_loss",
        "initial_variance_loss",
        "initial_covariance_loss",
        "pre_weight_l2_norm",
        "post_weight_l2_norm",
    ):
        assert key in as_dict
        assert math.isfinite(as_dict[key])
    assert as_dict["pre_weight_l2_norm"] >= 0.0
    assert as_dict["post_weight_l2_norm"] >= 0.0

    # Fail-fast validation on negative L2 norm and non-finite new fields
    base_res = dict(
        body_id="b",
        target_layer="latent",
        world_id="w",
        source_ids=("s",),
        n_anchors=4,
        n_edges=2,
        epochs=1,
        seed=0,
        initial_loss=1.0,
        initial_contrastive_loss=1.0,
        initial_variance_loss=0.0,
        initial_covariance_loss=0.0,
        final_loss=1.0,
        final_contrastive_loss=1.0,
        final_variance_loss=0.0,
        final_covariance_loss=0.0,
        pre_weight_l2_norm=1.0,
        post_weight_l2_norm=1.0,
        updated_param_names=("w",),
        frozen_param_names=(),
        loss_history=(1.0,),
    )
    for bad_norm_field in ("pre_weight_l2_norm", "post_weight_l2_norm"):
        for bad_val in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=bad_norm_field):
                GenesisResult(**{**base_res, bad_norm_field: bad_val})  # type: ignore[arg-type]
    for bad_loss_field in (
        "initial_contrastive_loss",
        "initial_variance_loss",
        "initial_covariance_loss",
    ):
        for bad_val in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match=bad_loss_field):
                GenesisResult(**{**base_res, bad_loss_field: bad_val})  # type: ignore[arg-type]


def test_genesis_config_soft_cosine_preset() -> None:
    """Task A-2: soft_cosine_preset exposes verified M8C-3 defaults, overrides, and validation."""
    preset = GenesisConfig.soft_cosine_preset()
    assert preset.epochs == 3000
    assert preset.lr == 3e-3
    assert preset.weight_decay == 2.0
    assert preset.temperature == 0.15
    assert preset.var_weight == 0.0
    assert preset.var_target == 0.5
    assert preset.cov_weight == 0.0
    assert preset.soft_norm_c == 0.5
    assert preset.lr_schedule == "constant"
    assert preset.betas == (0.9, 0.98)
    assert preset.grad_clip_norm == 5.0
    assert preset.seed == 0

    overridden = GenesisConfig.soft_cosine_preset(
        epochs=40,
        lr=1e-3,
        betas=[0.9, 0.95],  # type: ignore[arg-type]
        seed=42,
    )
    assert overridden.epochs == 40
    assert overridden.lr == 1e-3
    assert overridden.betas == (0.9, 0.95)
    assert overridden.seed == 42
    assert overridden.soft_norm_c == 0.5
    assert overridden.weight_decay == 2.0

    for bad_kwargs in (
        {"epochs": 0},
        {"lr": -1e-3},
        {"soft_norm_c": -0.5},
        {"lr_schedule": "step"},
        {"betas": (0.9, 1.0)},
    ):
        with pytest.raises(ValueError):
            GenesisConfig.soft_cosine_preset(**bad_kwargs)  # type: ignore[arg-type]


def test_genesis_config_collapse_risk_warning() -> None:
    """Task A-2: Risky config warns with UserWarning without raising; safe configs stay silent."""
    with pytest.warns(UserWarning, match="Collapse-risk"):
        risky_a = GenesisConfig(soft_norm_c=0.0, var_weight=0.0, weight_decay=0.5)
    assert risky_a.weight_decay == 0.5

    with pytest.warns(UserWarning, match="Collapse-risk"):
        risky_b = GenesisConfig.soft_cosine_preset(soft_norm_c=0.0)
    assert risky_b.soft_norm_c == 0.0

    safe_configs = (
        lambda: GenesisConfig(),
        lambda: GenesisConfig.soft_cosine_preset(),
        lambda: GenesisConfig(soft_norm_c=0.0, var_weight=0.1, weight_decay=2.0),
        lambda: GenesisConfig(soft_norm_c=0.0, var_weight=0.0, weight_decay=0.49),
    )
    for factory in safe_configs:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = factory()
        assert caught == [], f"Unexpected warnings for safe config: {[str(w.message) for w in caught]}"


def test_genesis_config_all_12_params_ofat() -> None:
    """Task A-2: One-Factor-at-a-Time verification proves all 12 GenesisConfig parameters are live."""
    world, view, ghost = _build_modular_fixture()

    base_kwargs: dict[str, Any] = {
        "epochs": 6,
        "lr": 3e-3,
        "weight_decay": 0.1,
        "temperature": 0.15,
        "var_weight": 1.0,
        "var_target": 0.5,
        "cov_weight": 0.1,
        "soft_norm_c": 0.5,
        "lr_schedule": "cosine",
        "betas": (0.9, 0.999),
        "grad_clip_norm": 0.01,
        "seed": 42,
    }

    def _run(overrides: dict[str, Any]) -> tuple[GenesisResult, dict[str, torch.Tensor]]:
        body = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=31)
        cfg = GenesisConfig(**{**base_kwargs, **overrides})
        res = sculpt_body_from_ghost(body, view, ghost, "latent", cfg)
        sd = {k: v.detach().clone() for k, v in body.model.state_dict().items()}
        return res, sd

    # Confirm the baseline unclipped upstream gradient norm strictly exceeds grad_clip_norm=0.01
    probe_body = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=31)
    x_t = torch.from_numpy(np.array(view.data, dtype=np.float32, copy=True))
    adj_t, w_t = ghost_graph_to_tensors(ghost)
    probe_body.model.train()
    _, probe_acts = probe_body.model.forward_with_features(x_t)  # type: ignore[operator]
    probe_loss = ghost_contrastive_loss(
        probe_acts["latent"],
        adj_t,
        w_t,
        temperature=base_kwargs["temperature"],
        var_weight=base_kwargs["var_weight"],
        var_target=base_kwargs["var_target"],
        cov_weight=base_kwargs["cov_weight"],
        soft_norm_c=base_kwargs["soft_norm_c"],
    )
    probe_loss.backward()
    grad_sq = 0.0
    for name, param in probe_body.model.named_parameters():
        if not name.startswith("head.") and param.grad is not None:
            grad_sq += float(torch.sum(param.grad.detach().to(dtype=torch.float64) ** 2).item())
    assert math.sqrt(grad_sq) > base_kwargs["grad_clip_norm"] * 5.0

    res_base, sd_base = _run({})

    deterministic_overrides: dict[str, Any] = {
        "epochs": 10,
        "lr": 1e-2,
        "weight_decay": 2.0,
        "temperature": 0.4,
        "var_weight": 3.0,
        "var_target": 0.005,
        "cov_weight": 1.0,
        "soft_norm_c": 2.0,
        "lr_schedule": "constant",
        "betas": (0.5, 0.9),
        "grad_clip_norm": 5.0,
    }
    for param_name, new_val in deterministic_overrides.items():
        res_mod, sd_mod = _run({param_name: new_val})
        hist_changed = res_mod.loss_history != res_base.loss_history
        params_changed = any(
            not torch.equal(sd_base[name], sd_mod[name])
            for name in res_base.updated_param_names
        )
        assert hist_changed or params_changed, f"OFAT knob {param_name!r} had no effect!"
        assert params_changed, f"OFAT knob {param_name!r} did not alter updated parameters!"
        if param_name == "epochs":
            assert len(res_mod.loss_history) == 10
            assert len(res_base.loss_history) == 6

    # 12th parameter: seed must drive PyTorch RNG deterministically on a stochastic BaseBody
    def _run_stochastic(seed_val: int) -> tuple[GenesisResult, dict[str, torch.Tensor]]:
        s_body = _StochasticDropoutBody(in_dim=view.data.shape[1], init_seed=7)
        s_cfg = GenesisConfig(**{**base_kwargs, "seed": seed_val})
        s_res = sculpt_body_from_ghost(s_body, view, ghost, "latent", s_cfg)
        s_sd = {k: v.detach().clone() for k, v in s_body.model.state_dict().items()}
        return s_res, s_sd

    res_s42_a, sd_s42_a = _run_stochastic(42)
    res_s42_b, sd_s42_b = _run_stochastic(42)
    res_s43, sd_s43 = _run_stochastic(43)
    assert res_s42_a.loss_history == res_s42_b.loss_history
    for k_name in sd_s42_a:
        assert torch.equal(sd_s42_a[k_name], sd_s42_b[k_name])
    assert res_s42_a.loss_history != res_s43.loss_history
    assert any(
        not torch.equal(sd_s42_a[name], sd_s43[name]) for name in res_s42_a.updated_param_names
    )
