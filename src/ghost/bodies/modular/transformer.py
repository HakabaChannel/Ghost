"""Modular arithmetic Transformer Body observing integer token pairs (M8A-2, R8A2-2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ghost.bodies.base import BaseBody
from ghost.bodies.modular.common import (
    build_modular_embedding_bundles,
    count_parameters,
    evaluate_classifier,
    load_torch_checkpoint,
    save_torch_checkpoint,
    seed_everything,
    to_int64_tensor,
    train_modular_classifier,
    validate_class_targets,
    validate_num_classes,
    validate_requested_layers,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView


class _ModTransformerNet(nn.Module):
    """Pure Pre-Norm Transformer over 2 residue tokens ``[a, b]`` without hardcoded math."""

    def __init__(
        self,
        p: int,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        num_layers: int = 1,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.p = int(p)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.dim_feedforward = int(dim_feedforward)
        self.num_layers = int(num_layers)
        self.latent_dim = int(latent_dim)

        self.token_embedding = nn.Embedding(self.p, self.d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 2, self.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    dim_feedforward=self.dim_feedforward,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.latent_proj = nn.Linear(2 * self.d_model, self.latent_dim)
        self.act = nn.GELU()
        self.head = nn.Linear(self.latent_dim, self.p)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tok = self.token_embedding(x) + self.pos_embedding  # (N, 2, d_model)
        token_embed_flat = tok.reshape(tok.shape[0], 2 * self.d_model)

        h = tok
        block_1_flat: torch.Tensor | None = None
        for idx, block in enumerate(self.blocks):
            h = block(h)
            if idx == 0:
                block_1_flat = h.reshape(h.shape[0], 2 * self.d_model)
        assert block_1_flat is not None

        h_norm = self.final_norm(h)
        h_concat = h_norm.reshape(h_norm.shape[0], 2 * self.d_model)
        latent = self.act(self.latent_proj(h_concat))
        logits = self.head(latent)

        return logits, {
            "token_embed": token_embed_flat,
            "block_1": block_1_flat,
            "latent": latent,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class ModTransformerBody(BaseBody):
    """Heterogeneous Phase 4 Body #1: Pre-Norm Transformer on ``tokens`` view ``(N, 2)``."""

    ARCHITECTURE: str = "mod_transformer"
    MODALITY: str = "tokens"

    def __init__(
        self,
        p: int = 59,
        body_id: str = "body_mod_transformer",
        *,
        world_id: str | None = None,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        num_layers: int = 1,
        latent_dim: int = 64,
        init_seed: int = 0,
        default_steps: int = 3000,
        default_lr: float = 1e-3,
        default_betas: tuple[float, float] = (0.9, 0.98),
        default_weight_decay: float = 1.0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._p = validate_num_classes(p, name="p")
        if d_model <= 0 or nhead <= 0 or dim_feedforward <= 0 or latent_dim <= 0:
            raise ValueError("d_model, nhead, dim_feedforward, and latent_dim must be positive.")
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        if num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2 (got {num_layers!r}).")

        self._body_id = body_id
        self._world_id = (
            f"modular_add_p{self._p}_v1" if world_id is None else str(world_id)
        )
        self._d_model = int(d_model)
        self._nhead = int(nhead)
        self._dim_feedforward = int(dim_feedforward)
        self._num_layers = int(num_layers)
        self._latent_dim = int(latent_dim)
        self._init_seed = int(init_seed)
        self._default_steps = int(default_steps)
        self._default_lr = float(default_lr)
        self._default_betas = (float(default_betas[0]), float(default_betas[1]))
        self._default_weight_decay = float(default_weight_decay)

        self._model = self._build_model(self._init_seed)
        self._last_history: list[dict[str, Any]] = []

    def _build_model(self, seed: int) -> _ModTransformerNet:
        seed_everything(seed)
        model = _ModTransformerNet(
            p=self._p,
            d_model=self._d_model,
            nhead=self._nhead,
            dim_feedforward=self._dim_feedforward,
            num_layers=self._num_layers,
            latent_dim=self._latent_dim,
        )
        model.eval()
        return model

    @property
    def body_id(self) -> str:
        return self._body_id

    @property
    def p(self) -> int:
        return self._p

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def parameter_count(self) -> int:
        return count_parameters(self._model)

    @property
    def available_layers(self) -> tuple[str, ...]:
        return ("token_embed", "block_1", "latent")

    def spec(self) -> BodySpec:
        return BodySpec(
            body_id=self._body_id,
            architecture=self.ARCHITECTURE,
            input_modality=self.MODALITY,
            input_shape=(2,),
            layer_dims={
                "token_embed": 2 * self._d_model,
                "block_1": 2 * self._d_model,
                "latent": self._latent_dim,
            },
            hyperparams={
                "world_id": self._world_id,
                "modality": self.MODALITY,
                "p": self._p,
                "parameter_count": self.parameter_count,
                "d_model": self._d_model,
                "nhead": self._nhead,
                "dim_feedforward": self._dim_feedforward,
                "num_layers": self._num_layers,
                "latent_dim": self._latent_dim,
                "activation": "gelu",
                "dropout": 0.0,
                "init_seed": self._init_seed,
                "default_steps": self._default_steps,
                "default_lr": self._default_lr,
                "default_betas": list(self._default_betas),
                "default_weight_decay": self._default_weight_decay,
            },
        )

    def _validate_view(self, view: ObservationView) -> np.ndarray:
        if not isinstance(view, ObservationView):
            raise ValueError("view must be an ObservationView instance.")
        if view.modality != self.MODALITY:
            raise ValueError(
                f"ModTransformerBody requires modality={self.MODALITY!r}, got {view.modality!r}."
            )
        if view.data.ndim != 2 or view.data.shape[1] != 2:
            raise ValueError(
                f"ModTransformerBody requires input shape (N, 2), got {view.data.shape}."
            )
        if np.issubdtype(view.data.dtype, np.bool_) or not np.issubdtype(
            view.data.dtype, np.integer
        ):
            raise ValueError(
                f"ModTransformerBody requires integer token dtype, got {view.data.dtype}."
            )
        arr = np.array(view.data, dtype=np.int64, copy=True, order="C")
        if arr.size > 0 and (bool(np.any(arr < 0)) or bool(np.any(arr >= self._p))):
            raise ValueError(
                f"ModTransformerBody token values must be in [0, {self._p})."
            )
        return arr

    def fit_with_checkpoints(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        steps: int | None = None,
        lr: float | None = None,
        betas: tuple[float, float] | None = None,
        weight_decay: float | None = None,
        checkpoint_steps: Sequence[int] = (),
        eval_view: ObservationView | None = None,
        eval_targets: np.ndarray | None = None,
        checkpoint_callback: Callable[[int, dict[str, Any], nn.Module], None] | None = None,
        reset_weights: bool = True,
    ) -> list[dict[str, Any]]:
        if not isinstance(reset_weights, bool):
            raise ValueError(f"reset_weights must be a bool (got {reset_weights!r}).")
        train_arr = self._validate_view(train_view)
        y_train = validate_class_targets(targets, train_view.n_anchors, self._p)

        if (eval_view is None) != (eval_targets is None):
            raise ValueError("eval_view and eval_targets must either both be provided or both be None.")

        eval_x_tensor: torch.Tensor | None = None
        eval_y_tensor: torch.Tensor | None = None
        if eval_view is not None and eval_targets is not None:
            eval_arr = self._validate_view(eval_view)
            y_eval = validate_class_targets(eval_targets, eval_view.n_anchors, self._p)
            eval_x_tensor = to_int64_tensor(eval_arr)
            eval_y_tensor = to_int64_tensor(y_eval)

        if reset_weights:
            self._model = self._build_model(seed)
        train_x_tensor = to_int64_tensor(train_arr)
        train_y_tensor = to_int64_tensor(y_train)

        eff_steps = self._default_steps if steps is None else steps
        history = train_modular_classifier(
            self._model,
            train_x_tensor,
            train_y_tensor,
            seed=seed,
            steps=eff_steps,
            lr=self._default_lr if lr is None else lr,
            betas=self._default_betas if betas is None else betas,
            weight_decay=self._default_weight_decay if weight_decay is None else weight_decay,
            checkpoint_steps=checkpoint_steps,
            eval_x=eval_x_tensor,
            eval_y=eval_y_tensor,
            checkpoint_callback=checkpoint_callback,
        )
        self._last_history = history
        return history

    def continue_fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        steps: int | None = None,
        lr: float | None = None,
        betas: tuple[float, float] | None = None,
        weight_decay: float | None = None,
        checkpoint_steps: Sequence[int] = (),
        eval_view: ObservationView | None = None,
        eval_targets: np.ndarray | None = None,
        checkpoint_callback: Callable[[int, dict[str, Any], nn.Module], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Continue fitting from the current model weights without re-initializing."""
        return self.fit_with_checkpoints(
            train_view,
            targets,
            seed=seed,
            steps=steps,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            checkpoint_steps=checkpoint_steps,
            eval_view=eval_view,
            eval_targets=eval_targets,
            checkpoint_callback=checkpoint_callback,
            reset_weights=False,
        )

    def fit(
        self,
        train_view: ObservationView,
        targets: np.ndarray,
        seed: int,
        *,
        steps: int | None = None,
        lr: float | None = None,
        betas: tuple[float, float] | None = None,
        weight_decay: float | None = None,
    ) -> None:
        eff_steps = self._default_steps if steps is None else steps
        self.fit_with_checkpoints(
            train_view,
            targets,
            seed=seed,
            steps=eff_steps,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            checkpoint_steps=(eff_steps,),
        )

    def predict_logits(self, view: ObservationView) -> np.ndarray:
        arr = self._validate_view(view)
        self._model.eval()
        with torch.no_grad():
            x_tensor = to_int64_tensor(arr)
            logits = self._model(x_tensor).detach().cpu().to(dtype=torch.float32).numpy()
        if not bool(np.all(np.isfinite(logits))):
            raise ValueError("ModTransformerBody.predict_logits produced non-finite values.")
        return logits

    def evaluate_accuracy(
        self, view: ObservationView, targets: np.ndarray
    ) -> tuple[float, float]:
        arr = self._validate_view(view)
        y = validate_class_targets(targets, view.n_anchors, self._p)
        return evaluate_classifier(self._model, to_int64_tensor(arr), to_int64_tensor(y))

    def extract_embeddings(
        self, view: ObservationView, layers: Sequence[str]
    ) -> dict[str, EmbeddingBundle]:
        arr = self._validate_view(view)
        requested = validate_requested_layers(layers, self.available_layers)
        self._model.eval()
        with torch.no_grad():
            x_tensor = to_int64_tensor(arr)
            _, activations = self._model.forward_with_features(x_tensor)
        return build_modular_embedding_bundles(self._body_id, view, activations, requested)

    def export_weights(self, path: str | Path) -> Path:
        config: dict[str, Any] = {
            "p": self._p,
            "world_id": self._world_id,
            "d_model": self._d_model,
            "nhead": self._nhead,
            "dim_feedforward": self._dim_feedforward,
            "num_layers": self._num_layers,
            "latent_dim": self._latent_dim,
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
        cfg = payload.get("config", {})
        if isinstance(cfg, dict) and "p" in cfg and int(cfg["p"]) != self._p:
            raise ValueError(
                f"Checkpoint modulus mismatch: expected p={self._p}, got {cfg['p']!r}."
            )
        self._model.load_state_dict(payload["state_dict"], strict=True)
        self._model.eval()
