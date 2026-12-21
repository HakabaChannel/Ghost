"""Genesis: labelless, arbitrary-layer Ghost inverse projection & diagnostics (M7A)."""

from __future__ import annotations

from ghost.genesis.conditioning import (
    GhostConditionConfig,
    GhostConditioner,
    extract_ghost_condition_vector,
)
from ghost.genesis.losses import ghost_contrastive_loss, ghost_graph_to_tensors
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.genesis.probe import (
    ClassificationProbeResult,
    LinearProbeResult,
    RepresentationHealth,
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
)
from ghost.genesis.sculptor import (
    GenesisConfig,
    GenesisResult,
    export_genesis_entry,
    make_shuffled_null_ghost,
    sculpt_body_from_ghost,
)
from ghost.genesis.weight_codec import (
    ParamSpec,
    WeightManifest,
    align_mlp_state_dict_to_reference,
    align_mlp_to_reference,
    build_weight_manifest,
    pack_model_weights,
    solve_linear_sum_assignment,
    unpack_model_weights,
)
from ghost.genesis.weight_diffusion import (
    ConditionalWeightDiffusion,
    WeightDiffusionConfig,
    WeightDiffusionTrainResult,
)

__all__ = [
    "ClassificationProbeResult",
    "ConditionalWeightDiffusion",
    "GenesisConfig",
    "GenesisResult",
    "GhostConditionConfig",
    "GhostConditioner",
    "LinearProbeResult",
    "ParamSpec",
    "RepresentationHealth",
    "WeightDiffusionConfig",
    "WeightDiffusionTrainResult",
    "WeightManifest",
    "align_mlp_state_dict_to_reference",
    "align_mlp_to_reference",
    "build_weight_manifest",
    "check_representation_health",
    "evaluate_frozen_classification_probe",
    "evaluate_frozen_linear_probe",
    "export_genesis_entry",
    "extract_ghost_condition_vector",
    "ghost_contrastive_loss",
    "ghost_graph_to_tensors",
    "make_rewired_null_ghost",
    "make_shuffled_null_ghost",
    "pack_model_weights",
    "sculpt_body_from_ghost",
    "solve_linear_sum_assignment",
    "unpack_model_weights",
]
