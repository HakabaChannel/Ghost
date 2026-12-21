"""Abstract World protocol for Project Ghost."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ghost.core.types import AnchorSet, LocalChart, ObservationView


class BaseWorld(ABC):
    """Abstract contract for a knowledge universe (World) in Project Ghost.

    Each World generates a canonical ``AnchorSet``, renders modality-specific
    ``ObservationView`` objects aligned to those anchors, and defines the
    ground-truth local neighborhood chart over the underlying manifold.
    """

    @property
    @abstractmethod
    def world_id(self) -> str:
        """Unique, stable identifier for this World."""

    @abstractmethod
    def sample_anchors(self, n: int, seed: int) -> AnchorSet:
        """Deterministically sample ``n`` anchors from the World's state space."""

    @abstractmethod
    def render_views(self, anchors: AnchorSet) -> dict[str, ObservationView]:
        """Render modality-specific observation views aligned to ``anchors``."""

    @abstractmethod
    def ground_truth_chart(self, anchors: AnchorSet, k: int) -> LocalChart:
        """Construct the ground-truth k-NN ``LocalChart`` on ``anchors``."""
