"""Causal Pre-Norm Transformer Body operating on ``tokens`` of ``FiniteGroupWorld``.

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.group.common import (
    DEFAULT_GROUP_LATENT_DIM,
    DEFAULT_GROUP_N_CLASSES,
    DEFAULT_GROUP_SEQ_LEN,
    DEFAULT_GROUP_VOCAB_SIZE,
    build_group_embedding_bundles,
    count_parameters,
    load_module_safetensors,
    save_module_safetensors,
    train_classification_model,
    validate_class_targets,
    validate_positive_int,
    validate_requested_layers,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView
from ghost.runtime import RuntimePrecisionConfig, autocast_context, resolve_runtime, seed_runtime

AVAILABLE_LAYERS: tuple[str, ...] = ("block_1", "block_2", "block_3", "latent")


def _validate_dropout(dropout: Any) -> float:
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float, np.integer, np.floating))
        or not math.isfinite(float(dropout))
        or not (0.0 <= float(dropout) < 1.0)
    ):
        raise ValueError(f"dropout must be a finite float in [0.0, 1.0) (got {dropout!r}).")
    return float(dropout)


class _CausalPreNormBlock(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_resid_drop = nn.Dropout(p=self.dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_1 = nn.Linear(d_model, dim_feedforward)
        self.ffn_act = nn.GELU()
        self.ffn_drop = nn.Dropout(p=self.dropout)
        self.ffn_2 = nn.Linear(dim_feedforward, d_model)
        self.ffn_resid_drop = nn.Dropout(p=self.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        u = self.norm1(x)
        qkv = self.qkv_proj(u).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(self.dropout if self.training else 0.0),
            is_causal=True,
        )
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        x = x + self.attn_resid_drop(self.out_proj(attn_out))
        x = x + self.ffn_resid_drop(
            self.ffn_2(self.ffn_drop(self.ffn_act(self.ffn_1(self.norm2(x)))))
        )
        return x


class _GroupTransformerNet(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        seq_len: int,
        num_layers: int = 3,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        latent_dim: int,
        n_classes: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_layers = validate_positive_int(num_layers, "num_layers")
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [
                _CausalPreNormBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.latent_drop = nn.Dropout(p=dropout)
        self.latent_proj = nn.Linear(d_model, latent_dim)
        self.latent_act = nn.GELU()
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.head = nn.Linear(latent_dim, n_classes)

    def forward_with_features(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.tok_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
        acts: dict[str, torch.Tensor] = {}
        last_idx = len(self.blocks) - 1
        for idx, block in enumerate(self.blocks):
            h = block(h)
            if idx == last_idx:
                h = self.final_norm(h)
            acts[f"block_{idx + 1}"] = h[:, -1, :]
        tail = acts[f"block_{len(self.blocks)}"]
        z = self.latent_norm(self.latent_act(self.latent_proj(self.latent_drop(tail))))
        logits = self.head(z)
        acts["latent"] = z
        return logits, acts

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(tokens)
        return logits


class GroupTransformerBody(BaseBody):
    """Causal Pre-Norm Transformer consuming raw generator token IDs ``(N, seq_len)``."""

    def __init__(
        self,
        body_id: str = "group_transformer",
        *,
        vocab_size: int = DEFAULT_GROUP_VOCAB_SIZE,
        seq_len: int = DEFAULT_GROUP_SEQ_LEN,
        num_layers: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 192,
        latent_dim: int = DEFAULT_GROUP_LATENT_DIM,
        n_classes: int = DEFAULT_GROUP_N_CLASSES,
        dropout: float = 0.0,
        init_seed: int = 0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._body_id = body_id
        self._vocab_size = validate_positive_int(vocab_size, "vocab_size")
        self._seq_len = validate_positive_int(seq_len, "seq_len")
        self._num_layers = validate_positive_int(num_layers, "num_layers")
        self._d_model = validate_positive_int(d_model, "d_model")
        self._nhead = validate_positive_int(nhead, "nhead")
        if self._d_model % self._nhead != 0:
            raise ValueError(
                f"d_model ({self._d_model}) must be divisible by nhead ({self._nhead})."
            )
        self._dim_feedforward = validate_positive_int(dim_feedforward, "dim_feedforward")
        self._latent_dim = validate_positive_int(latent_dim, "latent_dim")
        self._n_classes = validate_positive_int(n_classes, "n_classes")
        self._dropout = _validate_dropout(dropout)
        if isinstance(init_seed, bool) or not isinstance(init_seed, (int, np.integer)):
            raise ValueError(f"init_seed must be an integer (got {init_seed!r}).")
        self._init_seed = int(init_seed)
        self._available_layers: tuple[str, ...] = tuple(
            f"block_{i}" for i in range(1, self._num_layers + 1)
        ) + ("latent",)

        seed_runtime(self._init_seed)
        self._model = _GroupTransformerNet(
            vocab_size=self._vocab_size,
            seq_len=self._seq_len,
            num_layers=self._num_layers,
            d_model=self._d_model,
            nhead=self._nhead,
            dim_feedforward=self._dim_feedforward,
            latent_dim=self._latent_dim,
            n_classes=self._n_classes,
            dropout=self._dropout,
        )
        self._model.eval()
        self._last_train_report: dict[str, Any] | None = None

    @property
    def body_id(self) -> str:
        return self._body_id

    @property
    def available_layers(self) -> tuple[str, ...]:
        return self._available_layers

    @property
    def last_train_report(self) -> dict[str, Any] | None:
        return self._last_train_report

    def spec(self) -> BodySpec:
        layer_dims = {f"block_{i}": self._d_model for i in range(1, self._num_layers + 1)}
        layer_dims["latent"] = self._latent_dim
        return BodySpec(
            body_id=self._body_id,
            architecture="GroupTransformerBody",
            input_modality="tokens",
            input_shape=(self._seq_len,),
            layer_dims=layer_dims,
            hyperparams={
                "vocab_size": self._vocab_size,
                "seq_len": self._seq_len,
                "num_layers": self._num_layers,
                "causal": True,
                "d_model": self._d_model,
                "nhead": self._nhead,
                "dim_feedforward": self._dim_feedforward,
                "latent_dim": self._latent_dim,
                "n_classes": self._n_classes,
                "dropout": self._dropout,
                "init_seed": self._init_seed,
                "parameter_count": count_parameters(self._model),
            },
        )

    def _validate_view(self, view: ObservationView) -> np.ndarray:
        if not isinstance(view, ObservationView):
            raise ValueError("view must be an ObservationView instance.")
        if view.modality != "tokens":
            raise ValueError(
                f"GroupTransformerBody requires modality='tokens' (got {view.modality!r})."
            )
        arr = np.asarray(view.data)
        if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"tokens view data must have integer dtype (got {arr.dtype}).")
        if arr.ndim != 2 or arr.shape[1] != self._seq_len:
            raise ValueError(
                f"tokens view must have shape (N, {self._seq_len}), got {arr.shape}."
            )
        if arr.shape[0] != view.n_anchors:
            raise ValueError("tokens view leading dimension must match anchor_ids length.")
        if bool(np.any(arr < 0)) or bool(np.any(arr >= self._vocab_size)):
            raise ValueError(
                f"tokens values must be in [0, {self._vocab_size}), "
                f"got min={int(arr.min())}, max={int(arr.max())}."
            )
        return np.array(arr, dtype=np.int64, copy=True, order="C")

    def fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        epochs: int = 40,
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
        y = validate_class_targets(targets, train_view.n_anchors, self._n_classes)
        report = train_classification_model(
            self._model,
            x,
            y,
            input_is_long=True,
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

    def continue_fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.fit(train_view, targets, seed, **kwargs)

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
        req_layers = validate_requested_layers(layers, self._available_layers)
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
            return build_group_embedding_bundles(self._body_id, view, acts, req_layers)
        finally:
            self._model.train(was_training)

    def export_weights(self, path: str | Path) -> Path:
        return save_module_safetensors(self._model, path)

    def load_weights(self, path: str | Path) -> None:
        load_module_safetensors(self._model, path)
        self._model.eval()
