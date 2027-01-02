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
from ghost.eval.stats_audit import (
    audit_orthogonal_dof_support,
    audit_permutation_floor,
    compute_true_push_from_cand_lp,
    exact_mann_whitney_auroc,
    leave_one_out_sensitivity,
    mc_auroc_power_estimate,
    paired_auroc_diff_ci,
    sample_std_unbiased,
    stratified_bootstrap_auroc_ci,
)

__all__ = [
    "AlignmentProbeReport",
    "GhostFingerprint",
    "LayerConvergencePairReport",
    "LayerConvergenceReport",
    "LayerSelectionResult",
    "ParetoPoint",
    "ParetoSweepResult",
    "audit_orthogonal_dof_support",
    "audit_permutation_floor",
    "compute_ghost_fingerprint",
    "compute_per_node_knn_distance",
    "compute_regime_breakdown",
    "compute_regime_density_stats",
    "compute_soft_consensus_matrix",
    "compute_true_push_from_cand_lp",
    "evaluate_chart_against_ground_truth",
    "evaluate_ghost_against_ground_truth",
    "exact_mann_whitney_auroc",
    "leave_one_out_sensitivity",
    "linear_cka",
    "mc_auroc_power_estimate",
    "paired_auroc_diff_ci",
    "run_alignment_probe",
    "run_layer_convergence_probe",
    "sample_std_unbiased",
    "select_best_ghost_layers",
    "stratified_bootstrap_auroc_ci",
    "sweep_consensus_pareto",
]
