"""Labelless, arbitrary-layer Ghost inverse-projection engine (M7A, R7A-1).

Sculpts an untrained ``BaseBody`` solely from an unlabeled ``ObservationView``
and a consensus ``GhostGraph`` at any valid ``target_layer`` exposed in
``body.spec().layer_dims``.

Strictly domain-agnostic and labelless:
- ZERO target/label parameters in ``sculpt_body_from_ghost``.
- ZERO imports from ``ghost.worlds``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.registry import (
    compute_standardization_stats,
    save_body_registry_entry,
    seed_everything,
    to_float32_tensor,
    validate_seed,
)
from ghost.core.types import (
    BodyRegistryEntry,
    GhostGraph,
    ObservationView,
    assert_anchor_alignment,
)
from ghost.genesis.losses import ghost_contrastive_loss, ghost_graph_to_tensors


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_float(value: Any, name: str, *, min_value: float | None = None, strict_pos: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    return fval


_VALID_LR_SCHEDULES: tuple[str, ...] = ("cosine", "constant")


def _validate_betas(value: Any) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(
            f"betas must be a 2-tuple of finite floats in [0.0, 1.0) (got {value!r})."
        )
    validated: list[float] = []
    for idx, item in enumerate(value):
        fval = _validate_float(item, f"betas[{idx}]", min_value=0.0)
        if fval >= 1.0:
            raise ValueError(f"betas[{idx}] must be in [0.0, 1.0) (got {fval}).")
        validated.append(fval)
    return (validated[0], validated[1])


def _validate_lr_schedule(value: Any) -> str:
    if not isinstance(value, str) or value not in _VALID_LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {_VALID_LR_SCHEDULES} (got {value!r})."
        )
    return value


@dataclass(frozen=True)
class GenesisConfig:
    """Frozen hyperparameter configuration for labelless Ghost sculpting."""

    epochs: int = 220
    lr: float = 3e-3
    weight_decay: float = 1e-4
    temperature: float = 0.15
    var_weight: float = 1.0
    var_target: float = 0.5
    cov_weight: float = 0.04
    soft_norm_c: float = 0.0
    lr_schedule: str = "cosine"
    betas: tuple[float, float] = (0.9, 0.999)
    grad_clip_norm: float = 5.0
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "epochs", _validate_positive_int(self.epochs, "epochs"))
        object.__setattr__(self, "lr", _validate_float(self.lr, "lr", strict_pos=True))
        object.__setattr__(
            self, "weight_decay", _validate_float(self.weight_decay, "weight_decay", min_value=0.0)
        )
        object.__setattr__(
            self, "temperature", _validate_float(self.temperature, "temperature", strict_pos=True)
        )
        object.__setattr__(
            self, "var_weight", _validate_float(self.var_weight, "var_weight", min_value=0.0)
        )
        object.__setattr__(
            self, "var_target", _validate_float(self.var_target, "var_target", strict_pos=True)
        )
        object.__setattr__(
            self, "cov_weight", _validate_float(self.cov_weight, "cov_weight", min_value=0.0)
        )
        object.__setattr__(
            self, "soft_norm_c", _validate_float(self.soft_norm_c, "soft_norm_c", min_value=0.0)
        )
        object.__setattr__(self, "lr_schedule", _validate_lr_schedule(self.lr_schedule))
        object.__setattr__(self, "betas", _validate_betas(self.betas))
        object.__setattr__(
            self,
            "grad_clip_norm",
            _validate_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0),
        )
        object.__setattr__(self, "seed", validate_seed(self.seed))

        if self.soft_norm_c == 0.0 and self.var_weight == 0.0 and self.weight_decay >= 0.5:
            warnings.warn(
                "Collapse-risk GenesisConfig detected: soft_norm_c=0.0, var_weight=0.0, and "
                f"weight_decay={self.weight_decay} >= 0.5 can cause scale escape or "
                "representation collapse (M8C-3). Consider GenesisConfig.soft_cosine_preset() "
                "or setting var_weight > 0.0.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def soft_cosine_preset(
        cls,
        *,
        epochs: int = 3000,
        lr: float = 3e-3,
        weight_decay: float = 2.0,
        temperature: float = 0.15,
        var_weight: float = 0.0,
        var_target: float = 0.5,
        cov_weight: float = 0.0,
        soft_norm_c: float = 0.5,
        lr_schedule: str = "constant",
        betas: tuple[float, float] = (0.9, 0.98),
        grad_clip_norm: float = 5.0,
        seed: int = 0,
    ) -> GenesisConfig:
        """Return the unified Soft-Normalized Cosine preset verified in Phase 4 (M8C-3)."""
        return cls(
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            temperature=temperature,
            var_weight=var_weight,
            var_target=var_target,
            cov_weight=cov_weight,
            soft_norm_c=soft_norm_c,
            lr_schedule=lr_schedule,
            betas=betas,
            grad_clip_norm=grad_clip_norm,
            seed=seed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "temperature": self.temperature,
            "var_weight": self.var_weight,
            "var_target": self.var_target,
            "cov_weight": self.cov_weight,
            "soft_norm_c": self.soft_norm_c,
            "lr_schedule": self.lr_schedule,
            "betas": list(self.betas),
            "grad_clip_norm": self.grad_clip_norm,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class GenesisResult:
    """Frozen summary of a labelless Ghost sculpting run."""

    body_id: str
    target_layer: str
    world_id: str
    source_ids: tuple[str, ...]
    n_anchors: int
    n_edges: int
    epochs: int
    seed: int
    initial_loss: float
    initial_contrastive_loss: float
    initial_variance_loss: float
    initial_covariance_loss: float
    final_loss: float
    final_contrastive_loss: float
    final_variance_loss: float
    final_covariance_loss: float
    pre_weight_l2_norm: float
    post_weight_l2_norm: float
    updated_param_names: tuple[str, ...]
    frozen_param_names: tuple[str, ...]
    loss_history: tuple[float, ...]

    def __post_init__(self) -> None:
        for s_name in ("body_id", "target_layer", "world_id"):
            val = getattr(self, s_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{s_name} must be a non-empty string.")
        if not isinstance(self.source_ids, tuple) or len(self.source_ids) == 0:
            raise ValueError("source_ids must be a non-empty tuple of strings.")
        for i_name in ("n_anchors", "n_edges", "epochs"):
            object.__setattr__(self, i_name, _validate_positive_int(getattr(self, i_name), i_name))
        object.__setattr__(self, "seed", validate_seed(self.seed))
        for f_name in (
            "initial_loss",
            "initial_contrastive_loss",
            "initial_variance_loss",
            "initial_covariance_loss",
            "final_loss",
            "final_contrastive_loss",
            "final_variance_loss",
            "final_covariance_loss",
        ):
            object.__setattr__(self, f_name, _validate_float(getattr(self, f_name), f_name))
        for n_name in ("pre_weight_l2_norm", "post_weight_l2_norm"):
            object.__setattr__(
                self, n_name, _validate_float(getattr(self, n_name), n_name, min_value=0.0)
            )
        if not isinstance(self.updated_param_names, tuple) or len(self.updated_param_names) == 0:
            raise ValueError("updated_param_names must be a non-empty tuple of strings.")
        if not isinstance(self.frozen_param_names, tuple):
            raise ValueError("frozen_param_names must be a tuple of strings.")
        if not isinstance(self.loss_history, tuple) or len(self.loss_history) != self.epochs:
            raise ValueError("loss_history must be a tuple of length equal to epochs.")
        validated_hist = tuple(_validate_float(v, "loss_history") for v in self.loss_history)
        object.__setattr__(self, "loss_history", validated_hist)

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "target_layer": self.target_layer,
            "world_id": self.world_id,
            "source_ids": list(self.source_ids),
            "n_anchors": self.n_anchors,
            "n_edges": self.n_edges,
            "epochs": self.epochs,
            "seed": self.seed,
            "initial_loss": self.initial_loss,
            "initial_contrastive_loss": self.initial_contrastive_loss,
            "initial_variance_loss": self.initial_variance_loss,
            "initial_covariance_loss": self.initial_covariance_loss,
            "final_loss": self.final_loss,
            "final_contrastive_loss": self.final_contrastive_loss,
            "final_variance_loss": self.final_variance_loss,
            "final_covariance_loss": self.final_covariance_loss,
            "pre_weight_l2_norm": self.pre_weight_l2_norm,
            "post_weight_l2_norm": self.post_weight_l2_norm,
            "updated_param_names": list(self.updated_param_names),
            "frozen_param_names": list(self.frozen_param_names),
            "loss_history": list(self.loss_history),
        }


def make_shuffled_null_ghost(ghost_graph: GhostGraph, seed: int) -> GhostGraph:
    """Create a structure-preserving negative-control ``GhostGraph`` via node permutation.

    Preserves the exact edge count, degree distribution, and multiset of ``edge_weights``
    while randomly permuting node correspondences so manifold neighborhoods are destroyed.
    """
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")
    seed_val = validate_seed(seed)
    n_anchors = ghost_graph.n_anchors
    if n_anchors < 2:
        raise ValueError("ghost_graph must have at least 2 anchors to shuffle.")

    rng = np.random.default_rng(seed_val)
    orig_adj = np.asarray(ghost_graph.adjacency_indices, dtype=np.int64)
    identity = np.arange(n_anchors, dtype=np.int64)

    perm = rng.permutation(n_anchors).astype(np.int64)
    if np.array_equal(perm, identity):
        perm = perm.copy()
        perm[0], perm[1] = perm[1], perm[0]

    shuffled_adj = perm[orig_adj]
    # Guard against the rare event that a non-identity permutation preserves the edge list.
    for _ in range(16):
        if not np.array_equal(shuffled_adj, orig_adj):
            break
        perm = rng.permutation(n_anchors).astype(np.int64)
        shuffled_adj = perm[orig_adj]

    return GhostGraph(
        world_id=ghost_graph.world_id,
        anchor_ids=ghost_graph.anchor_ids,
        source_ids=ghost_graph.source_ids,
        adjacency_indices=shuffled_adj,
        edge_weights=np.array(ghost_graph.edge_weights, dtype=np.float64, copy=True),
        null_baseline_mean=ghost_graph.null_baseline_mean,
        null_baseline_std=ghost_graph.null_baseline_std,
        calibrated_alignment_score=0.0,
    )


def _extract_and_validate_inputs(body: BaseBody, train_view: ObservationView) -> np.ndarray:
    """Validate ``train_view`` against ``body`` and return finite int64 or float32 input array."""
    spec = body.spec()
    if train_view.modality != spec.input_modality:
        raise ValueError(
            f"ObservationView modality {train_view.modality!r} does not match "
            f"body {body.body_id!r} modality {spec.input_modality!r}."
        )

    raw_data = np.asarray(train_view.data)
    if np.issubdtype(raw_data.dtype, np.bool_) or not (
        np.issubdtype(raw_data.dtype, np.floating)
        or np.issubdtype(raw_data.dtype, np.integer)
    ):
        raise ValueError(
            f"train_view.data must have integer or floating dtype (got {raw_data.dtype})."
        )
    if np.issubdtype(raw_data.dtype, np.floating) and not bool(np.all(np.isfinite(raw_data))):
        raise ValueError("train_view.data must contain only finite values (no NaN/Inf).")

    validator = getattr(body, "_validate_view", None)
    if callable(validator):
        inputs = np.asarray(validator(train_view))
    else:
        if np.issubdtype(raw_data.dtype, np.integer):
            inputs = np.asarray(raw_data, dtype=np.int64)
        else:
            inputs = np.asarray(raw_data, dtype=np.float32)
        if inputs.shape[1:] != spec.input_shape:
            raise ValueError(
                f"train_view.data trailing shape {inputs.shape[1:]} does not match "
                f"body input_shape {spec.input_shape}."
            )

    if np.issubdtype(inputs.dtype, np.bool_) or not (
        np.issubdtype(inputs.dtype, np.floating)
        or np.issubdtype(inputs.dtype, np.integer)
    ):
        raise ValueError(
            f"Validated inputs must have integer or floating dtype (got {inputs.dtype})."
        )

    if np.issubdtype(inputs.dtype, np.integer):
        out_int = np.array(inputs, dtype=np.int64, copy=True)
        if not bool(np.all(np.isfinite(out_int))):
            raise ValueError("Validated inputs contain non-finite values.")
        return out_int

    out_float = np.asarray(inputs, dtype=np.float32)
    if not bool(np.all(np.isfinite(out_float))):
        raise ValueError("Validated inputs contain non-finite values.")
    return out_float


def _discover_upstream_parameters(
    model: nn.Module,
    x_sample: torch.Tensor,
    target_layer: str,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Partition model parameters into upstream vs downstream of ``target_layer`` via autograd."""
    named_params = list(model.named_parameters())
    if not named_params:
        raise ValueError("Body model has no parameters to sculpt.")

    model.train()
    _, probe_acts = model.forward_with_features(x_sample)  # type: ignore[operator]
    if not isinstance(probe_acts, Mapping) or target_layer not in probe_acts:
        raise ValueError(
            f"Model forward_with_features did not expose target_layer={target_layer!r}."
        )
    z_probe = probe_acts[target_layer]
    if not isinstance(z_probe, torch.Tensor) or z_probe.ndim != 2:
        raise ValueError(
            f"Activation for target_layer={target_layer!r} must be a 2D tensor."
        )

    params_only = [p for _, p in named_params]
    grads = torch.autograd.grad(
        z_probe.sum(),
        params_only,
        allow_unused=True,
        retain_graph=False,
    )

    upstream: list[tuple[str, nn.Parameter]] = []
    downstream: list[tuple[str, nn.Parameter]] = []
    for (name, param), grad in zip(named_params, grads):
        if grad is not None and param.requires_grad:
            upstream.append((name, param))
        else:
            downstream.append((name, param))

    if not upstream:
        raise ValueError(
            f"No trainable upstream parameters influence target_layer={target_layer!r}."
        )
    return upstream, downstream


@torch.no_grad()
def _compute_weight_l2_norm(model: nn.Module) -> float:
    """Compute the float64 Euclidean (L2) norm across all parameters of ``model``."""
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(torch.sum(param.detach().to(dtype=torch.float64) ** 2).item())
    return float(math.sqrt(sq_sum))


def sculpt_body_from_ghost(
    body: BaseBody,
    train_view: ObservationView,
    ghost_graph: GhostGraph,
    target_layer: str,
    config: GenesisConfig,
) -> GenesisResult:
    """Sculpt an untrained ``BaseBody`` strictly from unlabeled observations and a ``GhostGraph``.

    Parameters
    ----------
    body:
        Target ``BaseBody`` instance (must expose ``.model`` with ``forward_with_features``).
    train_view:
        Unlabeled ``ObservationView`` aligned to ``ghost_graph.anchor_ids``.
    ghost_graph:
        Consensus ``GhostGraph`` defining local manifold neighborhoods.
    target_layer:
        Name of any layer in ``body.spec().layer_dims`` where the Ghost geometry is injected.
        Only parameters strictly upstream of ``target_layer`` are updated; downstream layers
        and prediction heads remain untouched.
    config:
        Frozen ``GenesisConfig`` controlling deterministic optimization.
    """
    if not isinstance(body, BaseBody):
        raise ValueError("body must be a BaseBody instance.")
    if not isinstance(train_view, ObservationView):
        raise ValueError("train_view must be an ObservationView instance.")
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")
    if not isinstance(target_layer, str) or not target_layer.strip():
        raise ValueError("target_layer must be a non-empty string.")
    if not isinstance(config, GenesisConfig):
        raise ValueError("config must be a GenesisConfig instance.")

    spec = body.spec()
    if target_layer not in spec.layer_dims:
        raise ValueError(
            f"Unknown target_layer={target_layer!r} for body {body.body_id!r}. "
            f"Valid layers: {list(spec.layer_dims.keys())}."
        )

    # Enforce INV-2: strict anchor_ids alignment between train_view and ghost_graph.
    assert_anchor_alignment(train_view, ghost_graph)

    inputs = _extract_and_validate_inputs(body, train_view)

    model = getattr(body, "model", None)
    if not isinstance(model, nn.Module) or not callable(getattr(model, "forward_with_features", None)):
        raise ValueError(
            f"Body {body.body_id!r} must expose a PyTorch nn.Module with forward_with_features(x)."
        )

    is_integer_input = bool(np.issubdtype(inputs.dtype, np.integer))

    # Compute input standardization statistics strictly from train_view.data when supported
    # and inputs are continuous (skip for discrete integer token IDs).
    set_input_stats = getattr(model, "set_input_stats", None)
    if (not is_integer_input) and callable(set_input_stats) and inputs.ndim == 2:
        input_mean, input_std = compute_standardization_stats(inputs)
        set_input_stats(input_mean, input_std)

    seed_everything(config.seed)

    if is_integer_input:
        x_tensor = torch.as_tensor(inputs, dtype=torch.long)
    else:
        x_tensor = to_float32_tensor(inputs)
    adj_t, weights_t = ghost_graph_to_tensors(ghost_graph, device=x_tensor.device)

    probe_n = min(4, int(x_tensor.shape[0]))
    upstream, downstream = _discover_upstream_parameters(model, x_tensor[:probe_n], target_layer)
    upstream_params = [p for _, p in upstream]

    optimizer = torch.optim.AdamW(
        upstream_params,
        lr=float(config.lr),
        betas=config.betas,
        weight_decay=float(config.weight_decay),
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler | None
    if config.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(config.epochs, 1),
            eta_min=float(config.lr) * 0.05,
        )
    else:
        scheduler = None

    pre_weight_l2_norm = _compute_weight_l2_norm(model)

    model.train()
    loss_history: list[float] = []
    initial_components: dict[str, float] | None = None
    last_components: dict[str, float] = {
        "total_loss": 0.0,
        "contrastive_loss": 0.0,
        "variance_loss": 0.0,
        "covariance_loss": 0.0,
    }

    for epoch_idx in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        _, activations = model.forward_with_features(x_tensor)  # type: ignore[operator]
        z = activations[target_layer]
        loss, comps = ghost_contrastive_loss(
            z,
            adj_t,
            weights_t,
            temperature=config.temperature,
            var_weight=config.var_weight,
            var_target=config.var_target,
            cov_weight=config.cov_weight,
            soft_norm_c=config.soft_norm_c,
            return_components=True,
        )
        if not bool(torch.isfinite(loss).all().item()):
            raise ValueError("Non-finite loss encountered during Ghost sculpting.")

        loss.backward()
        if config.grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(upstream_params, max_norm=float(config.grad_clip_norm))
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_history.append(comps["total_loss"])
        if epoch_idx == 0:
            initial_components = comps
        last_components = comps

    model.eval()
    post_weight_l2_norm = _compute_weight_l2_norm(model)
    assert initial_components is not None

    return GenesisResult(
        body_id=body.body_id,
        target_layer=target_layer,
        world_id=ghost_graph.world_id,
        source_ids=ghost_graph.source_ids,
        n_anchors=ghost_graph.n_anchors,
        n_edges=ghost_graph.n_edges,
        epochs=config.epochs,
        seed=config.seed,
        initial_loss=loss_history[0],
        initial_contrastive_loss=initial_components["contrastive_loss"],
        initial_variance_loss=initial_components["variance_loss"],
        initial_covariance_loss=initial_components["covariance_loss"],
        final_loss=last_components["total_loss"],
        final_contrastive_loss=last_components["contrastive_loss"],
        final_variance_loss=last_components["variance_loss"],
        final_covariance_loss=last_components["covariance_loss"],
        pre_weight_l2_norm=pre_weight_l2_norm,
        post_weight_l2_norm=post_weight_l2_norm,
        updated_param_names=tuple(name for name, _ in upstream),
        frozen_param_names=tuple(name for name, _ in downstream),
        loss_history=tuple(loss_history),
    )


def export_genesis_entry(
    *,
    body: BaseBody,
    result: GenesisResult,
    atlas_id: str,
    weights_path: str | Path,
    entry_json_path: str | Path,
    metrics: Mapping[str, float],
    genesis_mode: str = "real_ghost",
    entry_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, BodyRegistryEntry]:
    """Export sculpted Body weights and a round-trip-verified ``BodyRegistryEntry``."""
    if not isinstance(body, BaseBody):
        raise ValueError("body must be a BaseBody instance.")
    if not isinstance(result, GenesisResult):
        raise ValueError("result must be a GenesisResult instance.")
    if not isinstance(genesis_mode, str) or not genesis_mode.strip():
        raise ValueError("genesis_mode must be a non-empty string.")

    saved_weights = body.export_weights(weights_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resolved_entry_id = (
        entry_id
        if entry_id is not None
        else f"genesis_{result.world_id}_{body.body_id}_{result.target_layer}"
    )

    metadata: dict[str, Any] = {
        "genesis_mode": genesis_mode,
        "target_layer": result.target_layer,
        "source_ids": list(result.source_ids),
        "seed": int(result.seed),
        "epochs": int(result.epochs),
        "n_anchors": int(result.n_anchors),
        "n_edges": int(result.n_edges),
        "updated_param_names": list(result.updated_param_names),
        "frozen_param_names": list(result.frozen_param_names),
    }
    if extra_metadata is not None:
        for key, val in extra_metadata.items():
            metadata[str(key)] = val

    entry = BodyRegistryEntry(
        entry_id=resolved_entry_id,
        body_spec=body.spec(),
        atlas_id=atlas_id,
        world_id=result.world_id,
        weights_path=saved_weights.as_posix(),
        metrics={str(k): float(v) for k, v in metrics.items()},
        created_at=created_at,
        metadata=metadata,
    )

    reloaded = BodyRegistryEntry.from_json(entry.to_json())
    if reloaded != entry:
        raise RuntimeError("BodyRegistryEntry JSON round-trip equivalence check failed.")

    saved_json = save_body_registry_entry(entry, entry_json_path)
    return saved_weights, saved_json, entry
