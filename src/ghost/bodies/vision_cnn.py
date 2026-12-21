"""Vision 2D-CNN Body observing 2-frame pendulum images (N, 2, 32, 32) (M3, R3-4)."""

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


class _VisionCNNNet(nn.Module):
    """Genuine 2D convolutional network with spatial downsampling and bottleneck."""

    def __init__(
        self,
        in_channels: int = 2,
        conv_channels: tuple[int, int, int] = (16, 32, 32),
        fc_hidden_dim: int = 64,
        latent_dim: int = 32,
        output_dim: int = 3,
        feature_pool_grid: int = 2,
    ) -> None:
        super().__init__()
        c1, c2, c3 = conv_channels
        self.conv_1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1)
        self.conv_2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.conv_3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.act = nn.GELU()

        # Spatial pooling preserves coarse quadrant layout for 2D (N, D) embeddings.
        self.embed_pool = nn.AdaptiveAvgPool2d((feature_pool_grid, feature_pool_grid))
        # Preserve 4x4 spatial grid before bottleneck so angular position is not lost.
        self.head_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.fc_1 = nn.Linear(c3 * 4 * 4, fc_hidden_dim)
        self.latent = nn.Linear(fc_hidden_dim, latent_dim)
        self.head = nn.Linear(latent_dim, output_dim)

        self.register_buffer("target_mean", torch.zeros(output_dim, dtype=torch.float32))
        self.register_buffer("target_std", torch.ones(output_dim, dtype=torch.float32))

    def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.target_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.target_std.copy_(torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        f1 = self.act(self.conv_1(x))
        f2 = self.act(self.conv_2(f1))
        f3 = self.act(self.conv_3(f2))

        pooled_head = self.head_pool(f3).flatten(start_dim=1)
        h_fc = self.act(self.fc_1(pooled_head))
        z = self.act(self.latent(h_fc))
        out_norm = self.head(z)

        activations = {
            "conv_1": self.embed_pool(f1).flatten(start_dim=1),
            "conv_2": self.embed_pool(f2).flatten(start_dim=1),
            "conv_3": self.embed_pool(f3).flatten(start_dim=1),
            "latent": z,
        }
        return out_norm, activations

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        out_norm, _ = self.forward_with_features(x)
        return out_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_norm = self.forward_normalized(x)
        return out_norm * self.target_std + self.target_mean


class VisionCNNBody(BaseBody):
    """Heterogeneous Body #2: 2D CNN operating on two-frame images ``(N, 2, 32, 32)``."""

    ARCHITECTURE: str = "vision_cnn"
    MODALITY: str = "image"

    def __init__(
        self,
        body_id: str = "body_vision_cnn",
        *,
        in_channels: int = 2,
        image_size: int = 32,
        conv_channels: tuple[int, int, int] = (16, 32, 32),
        fc_hidden_dim: int = 64,
        latent_dim: int = 32,
        output_dim: int = 3,
        feature_pool_grid: int = 2,
        init_seed: int = 0,
        default_epochs: int = 60,
        default_batch_size: int = 64,
        default_lr: float = 2e-3,
        default_weight_decay: float = 1e-4,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        if in_channels <= 0 or image_size < 8 or fc_hidden_dim <= 0 or latent_dim <= 0 or output_dim <= 0:
            raise ValueError("Channel/size/dimension parameters must be positive (image_size >= 8).")
        if len(conv_channels) != 3 or any(c <= 0 for c in conv_channels):
            raise ValueError("conv_channels must be a tuple of three positive integers.")
        if feature_pool_grid <= 0:
            raise ValueError("feature_pool_grid must be positive.")

        self._body_id = body_id
        self._in_channels = int(in_channels)
        self._image_size = int(image_size)
        self._conv_channels = (int(conv_channels[0]), int(conv_channels[1]), int(conv_channels[2]))
        self._fc_hidden_dim = int(fc_hidden_dim)
        self._latent_dim = int(latent_dim)
        self._output_dim = int(output_dim)
        self._feature_pool_grid = int(feature_pool_grid)
        self._init_seed = int(init_seed)
        self._default_epochs = int(default_epochs)
        self._default_batch_size = int(default_batch_size)
        self._default_lr = float(default_lr)
        self._default_weight_decay = float(default_weight_decay)

        seed_everything(self._init_seed)
        self._model = _VisionCNNNet(
            in_channels=self._in_channels,
            conv_channels=self._conv_channels,
            fc_hidden_dim=self._fc_hidden_dim,
            latent_dim=self._latent_dim,
            output_dim=self._output_dim,
            feature_pool_grid=self._feature_pool_grid,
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
        return ("conv_1", "conv_2", "conv_3", "latent")

    def spec(self) -> BodySpec:
        pool_area = self._feature_pool_grid * self._feature_pool_grid
        return BodySpec(
            body_id=self._body_id,
            architecture=self.ARCHITECTURE,
            input_modality=self.MODALITY,
            input_shape=(self._in_channels, self._image_size, self._image_size),
            layer_dims={
                "conv_1": self._conv_channels[0] * pool_area,
                "conv_2": self._conv_channels[1] * pool_area,
                "conv_3": self._conv_channels[2] * pool_area,
                "latent": self._latent_dim,
            },
            hyperparams={
                "conv_channels": list(self._conv_channels),
                "fc_hidden_dim": self._fc_hidden_dim,
                "latent_dim": self._latent_dim,
                "output_dim": self._output_dim,
                "feature_pool_grid": self._feature_pool_grid,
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
                f"VisionCNNBody requires modality={self.MODALITY!r}, got {view.modality!r}."
            )
        expected_tail = (self._in_channels, self._image_size, self._image_size)
        if view.data.ndim != 4 or view.data.shape[1:] != expected_tail:
            raise ValueError(
                f"VisionCNNBody requires input shape (N, {expected_tail[0]}, "
                f"{expected_tail[1]}, {expected_tail[2]}), got {view.data.shape}."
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
            raise ValueError("VisionCNNBody.predict produced non-finite values.")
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
            "in_channels": self._in_channels,
            "image_size": self._image_size,
            "conv_channels": list(self._conv_channels),
            "fc_hidden_dim": self._fc_hidden_dim,
            "latent_dim": self._latent_dim,
            "output_dim": self._output_dim,
            "feature_pool_grid": self._feature_pool_grid,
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
