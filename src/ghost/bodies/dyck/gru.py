"""2-layer GRU Body operating on the ``onehot_seq`` view of ``DyckWorld``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.dyck.common import (
    DEFAULT_LATENT_DIM,
    DEFAULT_MAX_DEPTH_SLOTS,
    DEFAULT_NUM_SLOT_CLASSES,
    DEFAULT_SEQ_LEN,
    DEFAULT_VOCAB_SIZE,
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

AVAILABLE_LAYERS: tuple[str, ...] = ("gru_1", "gru_2", "latent")


def _pool_seq(h: torch.Tensor) -> torch.Tensor:
    return torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)


class _DyckGRUNet(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_size: int,
        latent_dim: int,
        max_depth_slots: int,
        num_slot_classes: int,
    ) -> None:
        super().__init__()
        self.max_depth_slots = max_depth_slots
        self.num_slot_classes = num_slot_classes

        self.gru_1 = nn.GRU(input_size=input_dim, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.gru_2 = nn.GRU(input_size=hidden_size, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.latent_proj = nn.Linear(hidden_size * 2, latent_dim)
        self.latent_act = nn.GELU()
        self.head = nn.Linear(latent_dim, max_depth_slots * num_slot_classes)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h1, _ = self.gru_1(x)
        h2, _ = self.gru_2(h1)
        p1 = _pool_seq(h1)
        p2 = _pool_seq(h2)
        z = self.latent_act(self.latent_proj(p2))
        logits = self.head(z).reshape(x.shape[0], self.max_depth_slots, self.num_slot_classes)
        return logits, {"gru_1": p1, "gru_2": p2, "latent": z}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class DyckGRUBody(BaseBody):
    """2-layer GRU consuming one-hot sequences ``(N, seq_len, vocab_size)``."""

    def __init__(
        self,
        body_id: str = "dyck_gru",
        *,
        input_dim: int = DEFAULT_VOCAB_SIZE,
        seq_len: int = DEFAULT_SEQ_LEN,
        hidden_size: int = 64,
        latent_dim: int = DEFAULT_LATENT_DIM,
        max_depth_slots: int = DEFAULT_MAX_DEPTH_SLOTS,
        num_slot_classes: int = DEFAULT_NUM_SLOT_CLASSES,
        init_seed: int = 0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._body_id = body_id
        self._input_dim = validate_positive_int(input_dim, "input_dim")
        self._seq_len = validate_positive_int(seq_len, "seq_len")
        self._hidden_size = validate_positive_int(hidden_size, "hidden_size")
        self._latent_dim = validate_positive_int(latent_dim, "latent_dim")
        self._max_depth_slots = validate_positive_int(max_depth_slots, "max_depth_slots")
        self._num_slot_classes = validate_positive_int(num_slot_classes, "num_slot_classes")
        if isinstance(init_seed, bool) or not isinstance(init_seed, (int, np.integer)):
            raise ValueError(f"init_seed must be an integer (got {init_seed!r}).")
        self._init_seed = int(init_seed)

        seed_runtime(self._init_seed)
        self._model = _DyckGRUNet(
            input_dim=self._input_dim,
            hidden_size=self._hidden_size,
            latent_dim=self._latent_dim,
            max_depth_slots=self._max_depth_slots,
            num_slot_classes=self._num_slot_classes,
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
        return BodySpec(
            body_id=self._body_id,
            architecture="DyckGRUBody",
            input_modality="sequence",
            input_shape=(self._seq_len, self._input_dim),
            layer_dims={
                "gru_1": self._hidden_size * 2,
                "gru_2": self._hidden_size * 2,
                "latent": self._latent_dim,
            },
            hyperparams={
                "input_dim": self._input_dim,
                "seq_len": self._seq_len,
                "hidden_size": self._hidden_size,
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
        if view.modality != "sequence":
            raise ValueError(
                f"DyckGRUBody requires modality='sequence' (got {view.modality!r})."
            )
        arr = np.asarray(view.data, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != self._seq_len or arr.shape[2] != self._input_dim:
            raise ValueError(
                f"onehot_seq view must have shape (N, {self._seq_len}, {self._input_dim}), "
                f"got {arr.shape}."
            )
        if arr.shape[0] != view.n_anchors:
            raise ValueError("onehot_seq view leading dimension must match anchor_ids length.")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("onehot_seq view data must contain only finite values.")
        return np.array(arr, dtype=np.float32, copy=True, order="C")

    def fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        epochs: int = 35,
        batch_size: int = 64,
        lr: float = 4e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        grad_clip: float = 5.0,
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
