"""``ghost.probe`` — Domain-agnostic pure-NumPy LLM representation microscope (R-6a / exp17).

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``safetensors``, ``ghost.core``,
``ghost.eval``, ``ghost.genesis``, and ``ghost.probe`` are imported inside this
package. ZERO imports of ``torch``, ``transformers``, ``scipy``, ``sklearn``,
``pickle``, ``matplotlib``, ``ghost.worlds``, ``ghost.bodies``, ``ghost.viz``,
or ``ghost.runtime``.
"""

from __future__ import annotations

from ghost.probe.commutator import (
    CommutatorResult,
    compute_transition_edge_coverage,
    evaluate_sheaf_commutator,
)
from ghost.probe.io import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    compute_exp17_config_signature,
    load_activation_bundle,
    load_json_strict,
    pack_embedding_bundles_to_tensors,
    save_activation_bundle,
    save_json_atomic,
    unpack_tensors_to_embedding_bundles,
)
from ghost.probe.layer_control import (
    DepthLayerControlReport,
    DepthStepMetrics,
    analyze_depth_layer_control,
    mask_layer0_edges,
)
from ghost.probe.microscope import (
    MicroscopeConfig,
    evaluate_exp17_gates,
    run_microscope_analysis,
)
from ghost.probe.preprocess import (
    PREPROCESS_METHODS,
    ZERO_ROW_POLICIES,
    compute_effective_rank,
    preprocess_embeddings,
)
from ghost.probe.scenarios import (
    EXP17_FAMILIES,
    LENGTH_PARITY_MAX_RATIO,
    LENGTH_PARITY_MIN_RATIO,
    N_STATE_ACTIONS,
    STATE_BLOCK_SIZE,
    ScenarioPrompt,
    ScenarioSpec,
    audit_scenario_suite,
    build_exp17_scenarios,
)

__all__ = [
    "CommutatorResult",
    "DepthLayerControlReport",
    "DepthStepMetrics",
    "EXP17_BUNDLE_SCHEMA_VERSION",
    "EXP17_FAMILIES",
    "EXP17_PREPROCESS_VERSION",
    "EXP17_SCENARIO_VERSION",
    "LENGTH_PARITY_MAX_RATIO",
    "LENGTH_PARITY_MIN_RATIO",
    "MicroscopeConfig",
    "N_STATE_ACTIONS",
    "PREPROCESS_METHODS",
    "STATE_BLOCK_SIZE",
    "ScenarioPrompt",
    "ScenarioSpec",
    "ZERO_ROW_POLICIES",
    "analyze_depth_layer_control",
    "audit_scenario_suite",
    "build_exp17_scenarios",
    "compute_effective_rank",
    "compute_exp17_config_signature",
    "compute_transition_edge_coverage",
    "evaluate_exp17_gates",
    "evaluate_sheaf_commutator",
    "load_activation_bundle",
    "load_json_strict",
    "mask_layer0_edges",
    "pack_embedding_bundles_to_tensors",
    "preprocess_embeddings",
    "run_microscope_analysis",
    "save_activation_bundle",
    "save_json_atomic",
    "unpack_tensors_to_embedding_bundles",
]
