"""History Sequence 1D-CNN Body observing position-only history (N, H, 2) (M3, R3-5)."""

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


class _HistorySeqNet(nn.Module):
    """Temporal 1D convolutional network inferring velocity and future state from history."""

    def __init__(
        self,
        input_features: int = 2,
        conv_channels: tuple[int, int] = (32, 64),
        latent_dim: int = 32,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        c1, c2 = conv_channels
        self.seq_1 = nn.Conv1d(input_features, c1, kernel_size=3, padding=1)
        self.seq_2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.act = nn.GELU()

        # Combine latest temporal step and temporal mean to preserve direction and history.
        self.latent = nn.Linear(c2 * 2, latent_dim)
        self.head = nn.Linear(latent_dim, output_dim)

        self.register_buffer("target_mean", torch.zeros(output_dim, dtype=torch.float32))
        self.register_buffer("target_std", torch.ones(output_dim, dtype=torch.float32))

    def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.target_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.target_std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Input x has shape (N, H, C) -> transpose to (N, C, H) for Conv1d.
        xt = x.transpose(1, 2)
        h1 = self.act(self.seq_1(xt))
        h2 = self.act(self.seq_2(h1))

        seq_1_pooled = h1.mean(dim=-1)
        seq_2_latest = h2[:, :, -1]
        seq_2_mean = h2.mean(dim=-1)
        pooled = torch.cat([seq_2_latest, seq_2_mean], dim=1)

        z = self.act(self.latent(pooled))
        out_norm = self.head(z)

        activations = {
            "seq_1": seq_1_pooled,
            "seq_2": seq_2_latest,
            "latent": z,
        }
        return out_norm, activations

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        out_norm, _ = self.forward_with_features(x)
        return out_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_norm = self.forward_normalized(x)
        return out_norm * self.target_std + self.target_mean


class HistorySeqBody(BaseBody):
    """Heterogeneous Body #3: 1D-CNN operating on temporal sequences ``(N, H, C)`` (default ``C=2``)."""

    ARCHITECTURE: str = "history_seq_conv1d"
    MODALITY: str = "sequence"

    def __init__(
        self,
        body_id: str = "body_history_seq",
        *,
        sequence_length: int = 8,
        input_features: int | None = None,
        input_dim: int | None = None,
        conv_channels: tuple[int, int] = (32, 64),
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
        if input_features is not None and input_dim is not None:
            if int(input_features) != int(input_dim):
                raise ValueError(
                    f"Conflicting input_features ({input_features}) and input_dim ({input_dim})."
                )
            resolved_input_features = int(input_features)
        elif input_dim is not None:
            resolved_input_features = int(input_dim)
        elif input_features is not None:
            resolved_input_features = int(input_features)
        else:
            resolved_input_features = 2

        if sequence_length < 2 or resolved_input_features <= 0 or latent_dim <= 0 or output_dim <= 0:
            raise ValueError("sequence_length (>=2), input_features/input_dim (>=1), latent_dim, output_dim must be valid.")
        if len(conv_channels) != 2 or any(c <= 0 for c in conv_channels):
            raise ValueError("conv_channels must be a tuple of two positive integers.")

        self._body_id = body_id
        self._sequence_length = int(sequence_length)
        self._input_features = resolved_input_features
        self._conv_channels = (int(conv_channels[0]), int(conv_channels[1]))
        self._latent_dim = int(latent_dim)
        self._output_dim = int(output_dim)
        self._init_seed = int(init_seed)
        self._default_epochs = int(default_epochs)
        self._default_batch_size = int(default_batch_size)
        self._default_lr = float(default_lr)
        self._default_weight_decay = float(default_weight_decay)

        seed_everything(self._init_seed)
        self._model = _HistorySeqNet(
            input_features=self._input_features,
            conv_channels=self._conv_channels,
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
        return ("seq_1", "seq_2", "latent")

    def spec(self) -> BodySpec:
        return BodySpec(
            body_id=self._body_id,
            architecture=self.ARCHITECTURE,
            input_modality=self.MODALITY,
            input_shape=(self._sequence_length, self._input_features),
            layer_dims={
                "seq_1": self._conv_channels[0],
                "seq_2": self._conv_channels[1],
                "latent": self._latent_dim,
            },
            hyperparams={
                "sequence_length": self._sequence_length,
                "input_features": self._input_features,
                "conv_channels": list(self._conv_channels),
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
                f"HistorySeqBody requires modality={self.MODALITY!r}, got {view.modality!r}."
            )
        if view.data.ndim != 3 or view.data.shape[1] < 2 or view.data.shape[2] != self._input_features:
            raise ValueError(
                f"HistorySeqBody requires 3D input shape (N, H>=2, {self._input_features}), "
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
            raise ValueError("HistorySeqBody.predict produced non-finite values.")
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
            "sequence_length": self._sequence_length,
            "input_features": self._input_features,
            "conv_channels": list(self._conv_channels),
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
