"""Multi-scale Dilated Residual 2D Pair-Grid CNN Body operating on ``pair_grid`` of ``DyckWorld``.

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.dyck.common import (
    DEFAULT_LATENT_DIM,
    DEFAULT_MAX_DEPTH_SLOTS,
    DEFAULT_NUM_SLOT_CLASSES,
    DEFAULT_PAIR_CHANNELS,
    DEFAULT_SEQ_LEN,
    build_dyck_embedding_bundles,
    count_parameters,
    load_module_safetensors,
    save_module_safetensors,
    train_multi_slot_model,
    validate_positive_int,
    validate_requested_layers,
    validate_slot_targets,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView
from ghost.runtime import RuntimePrecisionConfig, autocast_context, resolve_runtime, seed_runtime

AVAILABLE_LAYERS: tuple[str, ...] = ("conv_1", "conv_2", "conv_3", "latent")


def _choose_group_count(channels: int) -> int:
    for cand in (8, 6, 5, 4, 2, 1):
        if channels % cand == 0:
            return cand
    return 1


def _extract_ordered_layer_summary(feat: torch.Tensor, n_bins: int = 4) -> torch.Tensor:
    """Order-preserving compact summary of a 2D pair feature map ``(N, C, L, L) -> (N, 2*C*n_bins)``."""
    diag = feat.diagonal(dim1=-2, dim2=-1)  # (N, C, L)
    last_col = feat[:, :, :, -1]  # (N, C, L)
    profiles = torch.cat([diag, last_col], dim=1)  # (N, 2*C, L)
    binned = F.adaptive_avg_pool1d(profiles, output_size=n_bins)  # (N, 2*C, n_bins)
    return binned.flatten(start_dim=1)


class _DyckPairCNNNet(nn.Module):
    """3-block dilated (1, 2, 4) residual 2D CNN with order-preserving 1D spatial readout."""

    def __init__(
        self,
        *,
        in_channels: int,
        seq_len: int,
        base_channels: int,
        readout_channels: int,
        readout_hidden_dim: int,
        latent_dim: int,
        max_depth_slots: int,
        num_slot_classes: int,
        summary_bins: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.base_channels = base_channels
        self.readout_channels = readout_channels
        self.readout_hidden_dim = readout_hidden_dim
        self.max_depth_slots = max_depth_slots
        self.num_slot_classes = num_slot_classes
        self.summary_bins = summary_bins

        num_groups = _choose_group_count(base_channels)

        self.conv_1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False)
        self.norm_1 = nn.GroupNorm(num_groups, base_channels)

        self.conv_2 = nn.Conv2d(
            base_channels, base_channels, kernel_size=3, padding=2, dilation=2, bias=False
        )
        self.norm_2 = nn.GroupNorm(num_groups, base_channels)

        self.conv_3 = nn.Conv2d(
            base_channels, base_channels, kernel_size=3, padding=4, dilation=4, bias=False
        )
        self.norm_3 = nn.GroupNorm(num_groups, base_channels)

        self.act = nn.GELU()

        # Order-preserving spatial readout: extract 1D profiles along L, compress channels via 1x1 Conv1d,
        # flatten preserving full position order (0..L-1) -> LayerNorm -> semantic bottleneck -> latent -> head.
        self.profile_compress = nn.Conv1d(base_channels * 4, readout_channels, kernel_size=1)
        flat_dim = readout_channels * seq_len
        bottleneck_dim = max(latent_dim * 2, readout_hidden_dim // 2)
        self.readout_norm = nn.LayerNorm(flat_dim)
        self.readout_drop = nn.Dropout(p=0.10)
        self.readout_fc = nn.Linear(flat_dim, readout_hidden_dim)
        self.readout_fc_norm = nn.LayerNorm(readout_hidden_dim)
        self.bottleneck_fc = nn.Linear(readout_hidden_dim, bottleneck_dim)
        self.bottleneck_norm = nn.LayerNorm(bottleneck_dim)
        self.latent_proj = nn.Linear(bottleneck_dim, latent_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.head = nn.Linear(latent_dim, max_depth_slots * num_slot_classes)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h1 = self.act(self.norm_1(self.conv_1(x)))
        h2 = h1 + self.act(self.norm_2(self.conv_2(h1)))
        h3 = h2 + self.act(self.norm_3(self.conv_3(h2)))

        diag3 = h3.diagonal(dim1=-2, dim2=-1)  # (N, C, L)
        last_col3 = h3[:, :, :, -1]  # (N, C, L)
        row_mean3 = h3.mean(dim=-1)  # (N, C, L)
        col_mean3 = h3.mean(dim=-2)  # (N, C, L)
        profiles = torch.cat([diag3, last_col3, row_mean3, col_mean3], dim=1)  # (N, 4*C, L)
        compressed = self.act(self.profile_compress(profiles))  # (N, c_out, L)
        flat_norm = self.readout_drop(self.readout_norm(compressed.flatten(start_dim=1)))
        h_fc = self.act(self.readout_fc_norm(self.readout_fc(flat_norm)))  # (N, readout_hidden_dim)
        h_bn = self.act(self.bottleneck_norm(self.bottleneck_fc(h_fc)))
        z = self.latent_norm(self.latent_proj(h_bn))  # (N, latent_dim)
        logits = self.head(z).reshape(x.shape[0], self.max_depth_slots, self.num_slot_classes)
        return logits, {
            "conv_1": _extract_ordered_layer_summary(h1, n_bins=self.summary_bins),
            "conv_2": _extract_ordered_layer_summary(h2, n_bins=self.summary_bins),
            "conv_3": h_fc,
            "latent": z,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class DyckPairCNNBody(BaseBody):
    """3-block dilated residual 2D CNN consuming purely syntactic pair grids ``(N, C, L, L)``."""

    def __init__(
        self,
        body_id: str = "dyck_pair_cnn",
        *,
        in_channels: int = DEFAULT_PAIR_CHANNELS,
        seq_len: int = DEFAULT_SEQ_LEN,
        base_channels: int = 20,
        readout_channels: int = 16,
        readout_hidden_dim: int = 128,
        latent_dim: int = DEFAULT_LATENT_DIM,
        max_depth_slots: int = DEFAULT_MAX_DEPTH_SLOTS,
        num_slot_classes: int = DEFAULT_NUM_SLOT_CLASSES,
        init_seed: int = 0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._body_id = body_id
        self._in_channels = validate_positive_int(in_channels, "in_channels")
        self._seq_len = validate_positive_int(seq_len, "seq_len")
        self._base_channels = validate_positive_int(base_channels, "base_channels")
        self._readout_channels = validate_positive_int(readout_channels, "readout_channels")
        self._readout_hidden_dim = validate_positive_int(readout_hidden_dim, "readout_hidden_dim")
        self._latent_dim = validate_positive_int(latent_dim, "latent_dim")
        self._max_depth_slots = validate_positive_int(max_depth_slots, "max_depth_slots")
        self._num_slot_classes = validate_positive_int(num_slot_classes, "num_slot_classes")
        if isinstance(init_seed, bool) or not isinstance(init_seed, (int, np.integer)):
            raise ValueError(f"init_seed must be an integer (got {init_seed!r}).")
        self._init_seed = int(init_seed)
        self._summary_bins = 4

        seed_runtime(self._init_seed)
        self._model = _DyckPairCNNNet(
            in_channels=self._in_channels,
            seq_len=self._seq_len,
            base_channels=self._base_channels,
            readout_channels=self._readout_channels,
            readout_hidden_dim=self._readout_hidden_dim,
            latent_dim=self._latent_dim,
            max_depth_slots=self._max_depth_slots,
            num_slot_classes=self._num_slot_classes,
            summary_bins=self._summary_bins,
        )
        self._model.eval()
        self._last_train_report: dict[str, Any] | None = None

    @property
    def body_id(self) -> str:
        return self._body_id

    @property
    def available_layers(self) -> tuple[str, ...]:
        return AVAILABLE_LAYERS

    @property
    def last_train_report(self) -> dict[str, Any] | None:
        return self._last_train_report

    def spec(self) -> BodySpec:
        summary_dim = 2 * self._base_channels * self._summary_bins
        return BodySpec(
            body_id=self._body_id,
            architecture="DyckPairCNNBody",
            input_modality="image",
            input_shape=(self._in_channels, self._seq_len, self._seq_len),
            layer_dims={
                "conv_1": summary_dim,
                "conv_2": summary_dim,
                "conv_3": self._readout_hidden_dim,
                "latent": self._latent_dim,
            },
            hyperparams={
                "in_channels": self._in_channels,
                "seq_len": self._seq_len,
                "base_channels": self._base_channels,
                "dilations": [1, 2, 4],
                "num_groups": _choose_group_count(self._base_channels),
                "readout_channels": self._readout_channels,
                "readout_hidden_dim": self._readout_hidden_dim,
                "latent_dim": self._latent_dim,
                "max_depth_slots": self._max_depth_slots,
                "num_slot_classes": self._num_slot_classes,
                "init_seed": self._init_seed,
                "parameter_count": count_parameters(self._model),
            },
        )

    def _validate_view(self, view: ObservationView) -> np.ndarray:
        if not isinstance(view, ObservationView):
            raise ValueError("view must be an ObservationView instance.")
        if view.modality != "image":
            raise ValueError(
                f"DyckPairCNNBody requires modality='image' (got {view.modality!r})."
            )
        arr = np.asarray(view.data, dtype=np.float32)
        if (
            arr.ndim != 4
            or arr.shape[1] != self._in_channels
            or arr.shape[2] != self._seq_len
            or arr.shape[3] != self._seq_len
        ):
            raise ValueError(
                f"pair_grid view must have shape (N, {self._in_channels}, {self._seq_len}, {self._seq_len}), "
                f"got {arr.shape}."
            )
        if arr.shape[0] != view.n_anchors:
            raise ValueError("pair_grid view leading dimension must match anchor_ids length.")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("pair_grid view data must contain only finite values.")
        return np.array(arr, dtype=np.float32, copy=True, order="C")

    def fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        grad_clip: float = 5.0,
        warmup_epochs: int = 2,
        runtime_config: RuntimePrecisionConfig | None = None,
    ) -> dict[str, Any]:
        x = self._validate_view(train_view)
        y = validate_slot_targets(
            targets, train_view.n_anchors, self._max_depth_slots, self._num_slot_classes
        )
        report = train_multi_slot_model(
            self._model,
            x,
            y,
            input_is_long=False,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            warmup_epochs=warmup_epochs,
            runtime_config=runtime_config,
        )
        self._last_train_report = report
        return report

    @torch.no_grad()
    def predict(
        self,
        view: ObservationView,
        *,
        runtime_config: RuntimePrecisionConfig | None = None,
    ) -> np.ndarray:
        x = self._validate_view(view)
        runtime = resolve_runtime(
            RuntimePrecisionConfig(device="cpu", use_bf16=False)
            if runtime_config is None
            else runtime_config
        )
        self._model.to(device=runtime.device)
        was_training = self._model.training
        self._model.eval()
        try:
            xb = torch.from_numpy(x).to(device=runtime.device)
            with autocast_context(runtime, phase="eval"):
                logits = self._model(xb)
            preds = torch.argmax(logits.to(dtype=torch.float32), dim=-1)
            return preds.detach().cpu().numpy().astype(np.int64)
        finally:
            self._model.train(was_training)

    @torch.no_grad()
    def extract_embeddings(
        self,
        view: ObservationView,
        layers: Sequence[str],
        *,
        runtime_config: RuntimePrecisionConfig | None = None,
    ) -> dict[str, EmbeddingBundle]:
        x = self._validate_view(view)
        req_layers = validate_requested_layers(layers, AVAILABLE_LAYERS)
        runtime = resolve_runtime(
            RuntimePrecisionConfig(device="cpu", use_bf16=False)
            if runtime_config is None
            else runtime_config
        )
        self._model.to(device=runtime.device)
        was_training = self._model.training
        self._model.eval()
        try:
            xb = torch.from_numpy(x).to(device=runtime.device)
            with autocast_context(runtime, phase="geometry"):
                _, acts = self._model.forward_with_features(xb)
            return build_dyck_embedding_bundles(self._body_id, view, acts, req_layers)
        finally:
            self._model.train(was_training)

    def export_weights(self, path: str | Path) -> Path:
        return save_module_safetensors(self._model, path)

    def load_weights(self, path: str | Path) -> None:
        load_module_safetensors(self._model, path)
        self._model.eval()
