"""Modular arithmetic Binary MLP Body observing MSB-first bit vectors (M8A-2, R8A2-2)."""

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
    to_float32_tensor,
    to_int64_tensor,
    train_modular_classifier,
    validate_class_targets,
    validate_num_classes,
    validate_requested_layers,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView


class _ModBinaryMLPNet(nn.Module):
    """Pure 3-layer GELU MLP over binary bit inputs symmetrized to ``{-1, +1}``."""

    def __init__(
        self,
        p: int,
        bit_width: int,
        hidden_dims: tuple[int, int] = (128, 128),
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.p = int(p)
        self.bit_width = int(bit_width)
        self.layer_1 = nn.Linear(2 * self.bit_width, hidden_dims[0])
        self.layer_2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.latent = nn.Linear(hidden_dims[1], latent_dim)
        self.head = nn.Linear(latent_dim, self.p)
        self.act = nn.GELU()

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_sym = 2.0 * x - 1.0
        h1 = self.act(self.layer_1(x_sym))
        h2 = self.act(self.layer_2(h1))
        z = self.act(self.latent(h2))
        logits = self.head(z)
        return logits, {
            "layer_1": h1,
            "layer_2": h2,
            "latent": z,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class ModBinaryMLPBody(BaseBody):
    """Heterogeneous Phase 4 Body #3: MLP on ``binary`` view ``(N, 2 * B)``."""

    ARCHITECTURE: str = "mod_binary_mlp"
    MODALITY: str = "binary"

    def __init__(
        self,
        p: int = 59,
        body_id: str = "body_mod_binary_mlp",
        *,
        world_id: str | None = None,
        hidden_dims: tuple[int, int] = (128, 128),
        latent_dim: int = 64,
        init_seed: int = 0,
        default_steps: int = 4000,
        default_lr: float = 1e-3,
        default_betas: tuple[float, float] = (0.9, 0.98),
        default_weight_decay: float = 1.0,
    ) -> None:
        if not isinstance(body_id, str) or not body_id.strip():
            raise ValueError("body_id must be a non-empty string.")
        self._p = validate_num_classes(p, name="p")
        if len(hidden_dims) != 2 or any(d <= 0 for d in hidden_dims):
            raise ValueError("hidden_dims must be a tuple of two positive integers.")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")

        self._body_id = body_id
        self._world_id = (
            f"modular_add_p{self._p}_v1" if world_id is None else str(world_id)
        )
        self._bit_width = int(self._p - 1).bit_length()
        self._input_dim = 2 * self._bit_width
        self._hidden_dims = (int(hidden_dims[0]), int(hidden_dims[1]))
        self._latent_dim = int(latent_dim)
        self._init_seed = int(init_seed)
        self._default_steps = int(default_steps)
        self._default_lr = float(default_lr)
        self._default_betas = (float(default_betas[0]), float(default_betas[1]))
        self._default_weight_decay = float(default_weight_decay)

        self._model = self._build_model(self._init_seed)
        self._last_history: list[dict[str, Any]] = []

    def _build_model(self, seed: int) -> _ModBinaryMLPNet:
        seed_everything(seed)
        model = _ModBinaryMLPNet(
            p=self._p,
            bit_width=self._bit_width,
            hidden_dims=self._hidden_dims,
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
    def bit_width(self) -> int:
        return self._bit_width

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
                "world_id": self._world_id,
                "modality": self.MODALITY,
                "p": self._p,
                "bit_width": self._bit_width,
                "parameter_count": self.parameter_count,
                "hidden_dims": list(self._hidden_dims),
                "latent_dim": self._latent_dim,
                "activation": "gelu",
                "symmetrize_inputs": True,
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
                f"ModBinaryMLPBody requires modality={self.MODALITY!r}, got {view.modality!r}."
            )
        if view.data.ndim != 2 or view.data.shape[1] != self._input_dim:
            raise ValueError(
                f"ModBinaryMLPBody requires input shape (N, {self._input_dim}), got {view.data.shape}."
            )
        return np.array(view.data, dtype=np.float32, copy=True, order="C")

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
            eval_x_tensor = to_float32_tensor(eval_arr)
            eval_y_tensor = to_int64_tensor(y_eval)

        if reset_weights:
            self._model = self._build_model(seed)
        train_x_tensor = to_float32_tensor(train_arr)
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
            x_tensor = to_float32_tensor(arr)
            logits = self._model(x_tensor).detach().cpu().to(dtype=torch.float32).numpy()
        if not bool(np.all(np.isfinite(logits))):
            raise ValueError("ModBinaryMLPBody.predict_logits produced non-finite values.")
        return logits

    def evaluate_accuracy(
        self, view: ObservationView, targets: np.ndarray
    ) -> tuple[float, float]:
        arr = self._validate_view(view)
        y = validate_class_targets(targets, view.n_anchors, self._p)
        return evaluate_classifier(self._model, to_float32_tensor(arr), to_int64_tensor(y))

    def extract_embeddings(
        self, view: ObservationView, layers: Sequence[str]
    ) -> dict[str, EmbeddingBundle]:
        arr = self._validate_view(view)
        requested = validate_requested_layers(layers, self.available_layers)
        self._model.eval()
        with torch.no_grad():
            x_tensor = to_float32_tensor(arr)
            _, activations = self._model.forward_with_features(x_tensor)
        return build_modular_embedding_bundles(self._body_id, view, activations, requested)

    def export_weights(self, path: str | Path) -> Path:
        config: dict[str, Any] = {
            "p": self._p,
            "bit_width": self._bit_width,
            "world_id": self._world_id,
            "hidden_dims": list(self._hidden_dims),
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
