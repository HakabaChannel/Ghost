"""Numeric MLP Body observing (sin(theta), cos(theta), omega) (M3, R3-3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.registry import (
    build_embedding_bundles,
    compute_standardization_stats,
    count_parameters,
    load_torch_checkpoint,
    save_torch_checkpoint,
    seed_everything,
    to_float32_tensor,
    train_supervised_regressor,
    validate_requested_layers,
    validate_targets,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView


class _NumericMLPNet(nn.Module):
    """Lightweight 3-layer MLP with internal input/target standardization buffers."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: tuple[int, int] = (64, 64),
        latent_dim: int = 32,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        self.layer_1 = nn.Linear(input_dim, hidden_dims[0])
        self.layer_2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.latent = nn.Linear(hidden_dims[1], latent_dim)
        self.head = nn.Linear(latent_dim, output_dim)
        self.act = nn.GELU()

        self.register_buffer("input_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(input_dim, dtype=torch.float32))
        self.register_buffer("target_mean", torch.zeros(output_dim, dtype=torch.float32))
        self.register_buffer("target_std", torch.ones(output_dim, dtype=torch.float32))

    def set_input_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.input_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.input_std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.target_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.target_std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_norm = (x - self.input_mean) / self.input_std
        h1 = self.act(self.layer_1(x_norm))
        h2 = self.act(self.layer_2(h1))
        z = self.act(self.latent(h2))
        out_norm = self.head(z)
        return out_norm, {
            "layer_1": h1,
            "layer_2": h2,
            "latent": z,
        }

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        out_norm, _ = self.forward_with_features(x)
        return out_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_norm = self.forward_normalized(x)
        return out_norm * self.target_std + self.target_mean


class NumericMLPBody(BaseBody):
    """Heterogeneous Body #1: MLP operating on numeric state vectors ``(N, 3)``."""

    ARCHITECTURE: str = "numeric_mlp"
    MODALITY: str = "numeric"

    def __init__(
        self,
        body_id: str = "body_numeric_mlp",
        *,
        input_dim: int = 3,
        hidden_dims: tuple[int, int] = (64, 64),
        latent_dim: int = 32,
        output_dim: int = 3,
        init_seed: int = 0,
        default_epochs: int = 80,
        default_batch_size: int = 64,
        default_lr: float = 3e-3,
        default_weight_decay: float = 1e-4,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        if input_dim <= 0 or latent_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim, latent_dim, and output_dim must be positive.")
        if len(hidden_dims) != 2 or any(d <= 0 for d in hidden_dims):
            raise ValueError("hidden_dims must be a tuple of two positive integers.")

        self._body_id = body_id
        self._input_dim = int(input_dim)
        self._hidden_dims = (int(hidden_dims[0]), int(hidden_dims[1]))
        self._latent_dim = int(latent_dim)
        self._output_dim = int(output_dim)
        self._init_seed = int(init_seed)
        self._default_epochs = int(default_epochs)
        self._default_batch_size = int(default_batch_size)
        self._default_lr = float(default_lr)
        self._default_weight_decay = float(default_weight_decay)

        seed_everything(self._init_seed)
        self._model = _NumericMLPNet(
            input_dim=self._input_dim,
            hidden_dims=self._hidden_dims,
            latent_dim=self._latent_dim,
            output_dim=self._output_dim,
        )
        self._model.eval()
        self._last_train_metrics: dict[str, float] = {}

    @property
    def body_id(self) -> str:
        return self._body_id

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def parameter_count(self) -> int:
        return count_parameters(self._model)

    @property
    def available_layers(self) -> tuple[str, ...]:
        return ("layer_1", "layer_2", "latent")

    def spec(self) -> BodySpec:
        return BodySpec(
            body_id=self._body_id,
            architecture=self.ARCHITECTURE,
            input_modality=self.MODALITY,
            input_shape=(self._input_dim,),
            layer_dims={
                "layer_1": self._hidden_dims[0],
                "layer_2": self._hidden_dims[1],
                "latent": self._latent_dim,
            },
            hyperparams={
                "hidden_dims": list(self._hidden_dims),
                "latent_dim": self._latent_dim,
                "output_dim": self._output_dim,
                "activation": "gelu",
                "init_seed": self._init_seed,
                "default_epochs": self._default_epochs,
                "default_batch_size": self._default_batch_size,
                "default_lr": self._default_lr,
                "default_weight_decay": self._default_weight_decay,
            },
        )

    def _validate_view(self, view: ObservationView) -> np.ndarray:
        if not isinstance(view, ObservationView):
            raise ValueError("view must be an ObservationView instance.")
        if view.modality != self.MODALITY:
            raise ValueError(
                f"NumericMLPBody requires modality={self.MODALITY!r}, got {view.modality!r}."
            )
        if view.data.ndim != 2 or view.data.shape[1] != self._input_dim:
            raise ValueError(
                f"NumericMLPBody requires input shape (N, {self._input_dim}), "
                f"got {view.data.shape}."
            )
        return np.asarray(view.data, dtype=np.float32)

    def fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        epochs: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        weight_decay: float | None = None,
    ) -> None:
        inputs = self._validate_view(train_view)
        y = validate_targets(targets, expected_n=train_view.n_anchors, expected_dim=self._output_dim)

        input_mean, input_std = compute_standardization_stats(inputs)
        self._model.set_input_stats(input_mean, input_std)

        self._last_train_metrics = train_supervised_regressor(
            self._model,
            inputs,
            y,
            seed=seed,
            epochs=self._default_epochs if epochs is None else epochs,
            batch_size=self._default_batch_size if batch_size is None else batch_size,
            lr=self._default_lr if lr is None else lr,
            weight_decay=self._default_weight_decay if weight_decay is None else weight_decay,
        )

    def predict(self, view: ObservationView) -> np.ndarray:
        inputs = self._validate_view(view)
        self._model.eval()
        with torch.no_grad():
            x_tensor = to_float32_tensor(inputs)
            preds = self._model(x_tensor).detach().cpu().to(dtype=torch.float64).numpy()
        if not bool(np.all(np.isfinite(preds))):
            raise ValueError("NumericMLPBody.predict produced non-finite values.")
        return preds

    def extract_embeddings(
        self, view: ObservationView, layers: Sequence[str]
    ) -> dict[str, EmbeddingBundle]:
        inputs = self._validate_view(view)
        requested = validate_requested_layers(layers, self.available_layers)
        self._model.eval()
        with torch.no_grad():
            x_tensor = to_float32_tensor(inputs)
            _, activations = self._model.forward_with_features(x_tensor)
        return build_embedding_bundles(self._body_id, view, activations, requested)

    def export_weights(self, path: str | Path) -> Path:
        config: dict[str, Any] = {
            "input_dim": self._input_dim,
            "hidden_dims": list(self._hidden_dims),
            "latent_dim": self._latent_dim,
            "output_dim": self._output_dim,
        }
        return save_torch_checkpoint(
            path,
            body_id=self._body_id,
            architecture=self.ARCHITECTURE,
            config=config,
            state_dict=self._model.state_dict(),
        )

    def load_weights(self, path: str | Path) -> None:
        payload = load_torch_checkpoint(path, expected_architecture=self.ARCHITECTURE)
        self._model.load_state_dict(payload["state_dict"], strict=True)
        self._model.eval()
