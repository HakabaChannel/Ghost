"""Abstract Body protocol for Project Ghost."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView


class BaseBody(ABC):
    """Abstract contract for a neural/model Body projecting a Ghost via a sensory view.

    A Body observes a World through a modality-specific ``ObservationView``,
    trains on supervised or self-supervised targets, exposes intermediate
    layer embeddings as ``EmbeddingBundle`` objects, and exports its weights
    for future ``body_registry`` / ``genesis`` Weight Diffusion workflows.
    """

    @property
    @abstractmethod
    def body_id(self) -> str:
        """Unique, stable identifier for this Body instance."""

    @abstractmethod
    def spec(self) -> BodySpec:
        """Return the frozen ``BodySpec`` describing this Body's architecture."""

    @abstractmethod
    def fit(self, train_view: ObservationView, targets: np.ndarray, seed: int) -> None:
        """Fit the Body deterministically on ``train_view`` and ``targets``."""

    @abstractmethod
    def extract_embeddings(
        self, view: ObservationView, layers: Sequence[str]
    ) -> dict[str, EmbeddingBundle]:
        """Extract layer-wise ``EmbeddingBundle`` representations aligned to ``view``."""

    @abstractmethod
    def export_weights(self, path: str | Path) -> Path:
        """Serialize trained weights to ``path`` and return the written ``Path``."""
