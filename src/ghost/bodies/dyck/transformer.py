"""3-layer Causal Pre-Norm Transformer Body operating on the ``tokens`` view of ``DyckWorld``.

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

AVAILABLE_LAYERS: tuple[str, ...] = ("block_1", "block_2", "block_3", "latent")


class _CausalPreNormBlock(nn.Module):
    """Single Pre-Norm Transformer block with strict upper-triangular causal self-attention."""

    def __init__(self, *, d_model: int, nhead: int, dim_feedforward: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_1 = nn.Linear(d_model, dim_feedforward)
        self.ffn_act = nn.GELU()
        self.ffn_2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        u = self.norm1(x)
        qkv = self.qkv_proj(u).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, L, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn_2(self.ffn_act(self.ffn_1(self.norm2(x))))
        return x


class _SlotQueryAttentionReadout(nn.Module):
    """Tail-anchored slot-query attention pooling over causal ``final_norm(h3)`` states."""

    def __init__(self, *, d_model: int, max_depth_slots: int, slot_dim: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_depth_slots = max_depth_slots
        self.slot_dim = slot_dim
        self.scale = 1.0 / math.sqrt(float(d_model))

        self.slot_queries = nn.Parameter(torch.zeros(1, max_depth_slots, d_model))
        nn.init.normal_(self.slot_queries, mean=0.0, std=0.02)
        self.query_from_tail = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.val_proj = nn.Linear(d_model, slot_dim)

    def forward(self, h_norm: torch.Tensor) -> torch.Tensor:
        tail = h_norm[:, -1, :]  # (B, D)
        q = self.slot_queries + self.query_from_tail(tail).unsqueeze(1)  # (B, S, D)
        k = self.key_proj(h_norm)  # (B, L, D)
        v = self.val_proj(h_norm)  # (B, L, Ds)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, S, L)
        weights = F.softmax(scores, dim=-1)
        slot_ctx = torch.matmul(weights, v).reshape(h_norm.shape[0], self.max_depth_slots * self.slot_dim)
        return torch.cat([tail, slot_ctx], dim=-1)


class _DyckTransformerNet(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        latent_dim: int,
        max_depth_slots: int,
        num_slot_classes: int,
        slot_readout_dim: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.max_depth_slots = max_depth_slots
        self.num_slot_classes = num_slot_classes
        self.slot_readout_dim = slot_readout_dim

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.block_1 = _CausalPreNormBlock(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward
        )
        self.block_2 = _CausalPreNormBlock(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward
        )
        self.block_3 = _CausalPreNormBlock(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.slot_readout = _SlotQueryAttentionReadout(
            d_model=d_model,
            max_depth_slots=max_depth_slots,
            slot_dim=slot_readout_dim,
        )
        readout_in_dim = d_model + max_depth_slots * slot_readout_dim
        self.readout_norm = nn.LayerNorm(readout_in_dim)
        self.latent_proj = nn.Linear(readout_in_dim, latent_dim)
        self.latent_act = nn.GELU()
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.head = nn.Linear(latent_dim, max_depth_slots * num_slot_classes)

    def forward_hidden_states(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return strictly causal sequence hidden states ``(h1, h2, final_norm(h3))``."""
        h = self.tok_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
        h1 = self.block_1(h)
        h2 = self.block_2(h1)
        h3 = self.final_norm(self.block_3(h2))
        return h1, h2, h3

    def forward_with_features(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h1, h2, h3 = self.forward_hidden_states(tokens)
        readout = self.readout_norm(self.slot_readout(h3))
        z = self.latent_norm(self.latent_act(self.latent_proj(readout)))
        logits = self.head(z).reshape(tokens.shape[0], self.max_depth_slots, self.num_slot_classes)
        return logits, {
            "block_1": h1[:, -1, :],
            "block_2": h2[:, -1, :],
            "block_3": h3[:, -1, :],
            "latent": z,
        }

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(tokens)
        return logits


class DyckTransformerBody(BaseBody):
    """3-layer Causal Pre-Norm Transformer consuming raw token IDs ``(N, seq_len)``."""

    def __init__(
        self,
        body_id: str = "dyck_transformer",
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        seq_len: int = DEFAULT_SEQ_LEN,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 192,
        latent_dim: int = DEFAULT_LATENT_DIM,
        max_depth_slots: int = DEFAULT_MAX_DEPTH_SLOTS,
        num_slot_classes: int = DEFAULT_NUM_SLOT_CLASSES,
        slot_readout_dim: int = 16,
        init_seed: int = 0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._body_id = body_id
        self._vocab_size = validate_positive_int(vocab_size, "vocab_size")
        self._seq_len = validate_positive_int(seq_len, "seq_len")
        self._d_model = validate_positive_int(d_model, "d_model")
        self._nhead = validate_positive_int(nhead, "nhead")
        if self._d_model % self._nhead != 0:
            raise ValueError(f"d_model ({self._d_model}) must be divisible by nhead ({self._nhead}).")
        self._dim_feedforward = validate_positive_int(dim_feedforward, "dim_feedforward")
        self._latent_dim = validate_positive_int(latent_dim, "latent_dim")
        self._max_depth_slots = validate_positive_int(max_depth_slots, "max_depth_slots")
        self._num_slot_classes = validate_positive_int(num_slot_classes, "num_slot_classes")
        self._slot_readout_dim = validate_positive_int(slot_readout_dim, "slot_readout_dim")
        if isinstance(init_seed, bool) or not isinstance(init_seed, (int, np.integer)):
            raise ValueError(f"init_seed must be an integer (got {init_seed!r}).")
        self._init_seed = int(init_seed)

        seed_runtime(self._init_seed)
        self._model = _DyckTransformerNet(
            vocab_size=self._vocab_size,
            seq_len=self._seq_len,
            d_model=self._d_model,
            nhead=self._nhead,
            dim_feedforward=self._dim_feedforward,
            latent_dim=self._latent_dim,
            max_depth_slots=self._max_depth_slots,
            num_slot_classes=self._num_slot_classes,
            slot_readout_dim=self._slot_readout_dim,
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
            architecture="DyckTransformerBody",
            input_modality="tokens",
            input_shape=(self._seq_len,),
            layer_dims={
                "block_1": self._d_model,
                "block_2": self._d_model,
                "block_3": self._d_model,
                "latent": self._latent_dim,
            },
            hyperparams={
                "vocab_size": self._vocab_size,
                "seq_len": self._seq_len,
                "num_layers": 3,
                "causal": True,
                "d_model": self._d_model,
                "nhead": self._nhead,
                "dim_feedforward": self._dim_feedforward,
                "slot_readout_dim": self._slot_readout_dim,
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
        if view.modality != "tokens":
            raise ValueError(
                f"DyckTransformerBody requires modality='tokens' (got {view.modality!r})."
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
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        grad_clip: float = 5.0,
        warmup_epochs: int = 3,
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
