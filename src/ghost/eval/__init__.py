"""Domain-agnostic evaluation metrics, fingerprints, observatory probes, M4.5 calibration, and M6.5 upgrades."""

from ghost.eval.layer_selector import (
    LayerSelectionResult,
    select_best_ghost_layers,
)
from ghost.eval.metrics import (
    GhostFingerprint,
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
    linear_cka,
)
from ghost.eval.pareto import (
    ParetoPoint,
    ParetoSweepResult,
    compute_per_node_knn_distance,
    compute_regime_density_stats,
    compute_soft_consensus_matrix,
    sweep_consensus_pareto,
)
from ghost.eval.probes import (
    AlignmentProbeReport,
    LayerConvergencePairReport,
    LayerConvergenceReport,
    compute_regime_breakdown,
    run_alignment_probe,
    run_layer_convergence_probe,
)

__all__ = [
    "AlignmentProbeReport",
    "GhostFingerprint",
    "LayerConvergencePairReport",
    "LayerConvergenceReport",
    "LayerSelectionResult",
    "ParetoPoint",
    "ParetoSweepResult",
    "compute_ghost_fingerprint",
    "compute_per_node_knn_distance",
    "compute_regime_breakdown",
    "compute_regime_density_stats",
    "compute_soft_consensus_matrix",
    "evaluate_chart_against_ground_truth",
    "evaluate_ghost_against_ground_truth",
    "linear_cka",
    "run_alignment_probe",
    "run_layer_convergence_probe",
    "select_best_ghost_layers",
    "sweep_consensus_pareto",
]
