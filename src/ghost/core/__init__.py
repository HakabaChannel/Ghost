"""Domain- and model-agnostic core contracts and math engine for Project Ghost."""

from ghost.core.consensus import ConsensusResult, extract_consensus_ghost
from ghost.core.knn import (
    build_local_chart,
    chart_to_adjacency_mask,
    chart_to_neighbor_sets,
)
from ghost.core.null_calibration import (
    CalibrationResult,
    LayerMaxCalibrationResult,
    calibrate_layer_matrix_max,
    calibrate_pair,
    compute_local_overlap,
)
from ghost.core.types import (
    AnchorSet,
    BodyRegistryEntry,
    BodySpec,
    EmbeddingBundle,
    GhostAtlas,
    GhostGraph,
    LocalChart,
    ObservationView,
    assert_anchor_alignment,
    assert_disjoint_anchor_sets,
)

__all__ = [
    "AnchorSet",
    "BodyRegistryEntry",
    "BodySpec",
    "CalibrationResult",
    "ConsensusResult",
    "EmbeddingBundle",
    "GhostAtlas",
    "GhostGraph",
    "LayerMaxCalibrationResult",
    "LocalChart",
    "ObservationView",
    "assert_anchor_alignment",
    "assert_disjoint_anchor_sets",
    "build_local_chart",
    "calibrate_layer_matrix_max",
    "calibrate_pair",
    "chart_to_adjacency_mask",
    "chart_to_neighbor_sets",
    "compute_local_overlap",
    "extract_consensus_ghost",
]
