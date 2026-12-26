"""Headless visualization and HTML observatory report builders (M4, M4.5 & M6)."""

from ghost.viz.atlas_viewer import (
    plot_layer_convergence_heatmaps,
    plot_phase_space_ghost_map,
    plot_purity_and_regime_breakdown,
    plot_untrained_vs_trained_alignment,
    render_html_report,
)
from ghost.viz.calibration_viewer import (
    plot_consensus_pareto_pr_curve,
    plot_separatrix_density_control,
    render_calibration_html_report,
)
from ghost.viz.lorenz_viewer import (
    plot_cross_world_atlas_comparison,
    plot_lorenz_attractor_ghost_map,
    plot_lorenz_pareto_and_regime_density,
    render_lorenz_html_report,
)
from ghost.viz.genesis_viewer import (
    plot_cross_world_genesis_comparison,
    plot_layer_injection_ablation,
    plot_loss_and_rank_health,
    plot_three_condition_control,
    render_genesis_html_report,
)
from ghost.viz.upgrade_viewer import (
    plot_layer_selection_ablation,
    plot_lcc_nonzero_spectrum_comparison,
    render_upgrade_html_report,
)
from ghost.viz.continuous_diffusion_viewer import (
    plot_condition_space_and_rewired_separation,
    plot_continuous_manifold_pc12,
    plot_interp_four_condition_and_rewired_null,
    render_continuous_diffusion_html_report,
)
from ghost.viz.grokking_viewer import (
    plot_grokking_phase_transition_dynamics,
    plot_layer_s1_vs_t2_and_convergence,
    plot_s1_circle_ghost_topology,
    plot_three_world_atlas_comparison,
    plot_wd_vs_null_and_rewired_control,
    render_grokking_html_report,
)
from ghost.viz.instant_grokking_viewer import (
    plot_frozen_probe_and_speedup_bars,
    plot_geometry_and_fourier_shift,
    plot_instant_grokking_curves,
    plot_teacher_ghost_and_controls,
    render_instant_grokking_html_report,
)
from ghost.viz.weight_diffusion_viewer import (
    plot_alignment_and_subspace_diagnostics,
    plot_novelty_and_diversity_analysis,
    plot_sculpting_vs_diffusion_and_ood,
    plot_zero_grad_four_condition_control,
    render_weight_diffusion_html_report,
)
from ghost.viz.unified_3world_wd_viewer import (
    plot_alignment_and_svd_ceiling,
    plot_condition_and_weight_manifolds,
    plot_ofat_ood_decay_ablation,
    plot_three_world_causal_comparison,
    render_all_unified_3world_wd_artifacts,
    render_unified_3world_wd_html_report,
)
from ghost.viz.maze_ood_viewer import (
    plot_four_world_fault_closure,
    plot_four_world_wd_causal_and_ofat,
    plot_maze_geometry_and_consensus,
    plot_two_axis_ood_and_phase_transition,
    render_all_maze_ood_artifacts,
    render_maze_ood_html_report,
)
from ghost.viz.dyck_ood_viewer import (
    plot_depth_phase_transition_and_sensitivity,
    plot_dfa_contrast_and_broken_noise_audit,
    plot_dyck_bodies_and_consensus,
    plot_four_to_five_world_fault_closure,
    render_all_dyck_ood_artifacts,
    render_dyck_ood_html_report,
)
from ghost.viz.u3_lora_wd_viewer import (
    plot_cfg_and_ood_ofat_diagnostics,
    plot_corpus_and_normalization_ofat,
    plot_five_world_causal_and_direct_gap,
    plot_reflow_distillation_pareto,
    render_all_u3_lora_wd_artifacts,
    render_u3_lora_wd_html_report,
)

__all__ = [
    "plot_alignment_and_subspace_diagnostics",
    "plot_alignment_and_svd_ceiling",
    "plot_cfg_and_ood_ofat_diagnostics",
    "plot_condition_and_weight_manifolds",
    "plot_condition_space_and_rewired_separation",
    "plot_consensus_pareto_pr_curve",
    "plot_continuous_manifold_pc12",
    "plot_corpus_and_normalization_ofat",
    "plot_cross_world_atlas_comparison",
    "plot_cross_world_genesis_comparison",
    "plot_depth_phase_transition_and_sensitivity",
    "plot_dfa_contrast_and_broken_noise_audit",
    "plot_dyck_bodies_and_consensus",
    "plot_five_world_causal_and_direct_gap",
    "plot_four_to_five_world_fault_closure",
    "plot_four_world_fault_closure",
    "plot_four_world_wd_causal_and_ofat",
    "plot_frozen_probe_and_speedup_bars",
    "plot_geometry_and_fourier_shift",
    "plot_grokking_phase_transition_dynamics",
    "plot_instant_grokking_curves",
    "plot_interp_four_condition_and_rewired_null",
    "plot_layer_convergence_heatmaps",
    "plot_layer_injection_ablation",
    "plot_layer_s1_vs_t2_and_convergence",
    "plot_layer_selection_ablation",
    "plot_lcc_nonzero_spectrum_comparison",
    "plot_lorenz_attractor_ghost_map",
    "plot_lorenz_pareto_and_regime_density",
    "plot_loss_and_rank_health",
    "plot_maze_geometry_and_consensus",
    "plot_novelty_and_diversity_analysis",
    "plot_ofat_ood_decay_ablation",
    "plot_phase_space_ghost_map",
    "plot_purity_and_regime_breakdown",
    "plot_reflow_distillation_pareto",
    "plot_s1_circle_ghost_topology",
    "plot_sculpting_vs_diffusion_and_ood",
    "plot_separatrix_density_control",
    "plot_teacher_ghost_and_controls",
    "plot_three_condition_control",
    "plot_three_world_atlas_comparison",
    "plot_three_world_causal_comparison",
    "plot_two_axis_ood_and_phase_transition",
    "plot_untrained_vs_trained_alignment",
    "plot_wd_vs_null_and_rewired_control",
    "plot_zero_grad_four_condition_control",
    "render_all_dyck_ood_artifacts",
    "render_all_maze_ood_artifacts",
    "render_all_u3_lora_wd_artifacts",
    "render_all_unified_3world_wd_artifacts",
    "render_calibration_html_report",
    "render_continuous_diffusion_html_report",
    "render_dyck_ood_html_report",
    "render_genesis_html_report",
    "render_grokking_html_report",
    "render_html_report",
    "render_instant_grokking_html_report",
    "render_lorenz_html_report",
    "render_maze_ood_html_report",
    "render_u3_lora_wd_html_report",
    "render_unified_3world_wd_html_report",
    "render_upgrade_html_report",
    "render_weight_diffusion_html_report",
]
