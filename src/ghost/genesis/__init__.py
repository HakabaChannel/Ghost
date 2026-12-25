"""Genesis: labelless, arbitrary-layer Ghost inverse projection & diagnostics (M7A)."""

from __future__ import annotations

from ghost.genesis.canonical_corpus import (
    CanonicalAlignmentReport,
    align_canonical_trunk_corpus,
    assert_disjoint_anchor_sets,
    build_frozen_orthogonal_input_adapter,
    evaluate_svd_reconstruction_ceiling,
)
from ghost.genesis.conditioning import (
    GhostConditionConfig,
    GhostConditioner,
    extract_ghost_condition_vector,
    extract_ghost_geodesic_vector,
    extract_ghost_topology_vector,
    ghost_condition_feature_names,
    ghost_geodesic_feature_names,
)
from ghost.genesis.losses import ghost_contrastive_loss, ghost_graph_to_tensors
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.genesis.ood_detector import (
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    TwoAxisOODResult,
)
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
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    InputAdapter,
    OutputHead,
    ParamSpec,
    WeightManifest,
    align_mlp_state_dict_to_reference,
    align_mlp_to_reference,
    build_weight_manifest,
    load_canonical_model_safetensors,
    load_canonical_trunk_safetensors,
    pack_model_weights,
    save_canonical_model_safetensors,
    save_canonical_trunk_safetensors,
    solve_linear_sum_assignment,
    unpack_model_weights,
)
from ghost.genesis.weight_diffusion import (
    ConditionalWeightDiffusion,
    WeightDiffusionConfig,
    WeightDiffusionTrainResult,
)

__all__ = [
    "CanonicalAlignmentReport",
    "CanonicalMLPTrunk",
    "CanonicalTrunkConfig",
    "CanonicalTrunkModel",
    "ClassificationProbeResult",
    "ConditionalWeightDiffusion",
    "GenesisConfig",
    "GenesisResult",
    "GhostConditionConfig",
    "GhostConditioner",
    "InputAdapter",
    "LinearProbeResult",
    "OutputHead",
    "ParamSpec",
    "RepresentationHealth",
    "TwoAxisOODConfig",
    "TwoAxisOODDetector",
    "TwoAxisOODResult",
    "WeightDiffusionConfig",
    "WeightDiffusionTrainResult",
    "WeightManifest",
    "align_canonical_trunk_corpus",
    "align_mlp_state_dict_to_reference",
    "align_mlp_to_reference",
    "assert_disjoint_anchor_sets",
    "build_frozen_orthogonal_input_adapter",
    "build_weight_manifest",
    "check_representation_health",
    "evaluate_frozen_classification_probe",
    "evaluate_frozen_linear_probe",
    "evaluate_svd_reconstruction_ceiling",
    "export_genesis_entry",
    "extract_ghost_condition_vector",
    "extract_ghost_geodesic_vector",
    "extract_ghost_topology_vector",
    "ghost_condition_feature_names",
    "ghost_geodesic_feature_names",
    "ghost_contrastive_loss",
    "ghost_graph_to_tensors",
    "load_canonical_model_safetensors",
    "load_canonical_trunk_safetensors",
    "make_rewired_null_ghost",
    "make_shuffled_null_ghost",
    "pack_model_weights",
    "save_canonical_model_safetensors",
    "save_canonical_trunk_safetensors",
    "sculpt_body_from_ghost",
    "solve_linear_sum_assignment",
    "unpack_model_weights",
]
