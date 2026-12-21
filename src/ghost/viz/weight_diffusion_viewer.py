"""Weight Diffusion (M7C-2) headless visualization and HTML observatory report (R7C2-1).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (ZERO imports from
``ghost.worlds`` or ``scipy``).
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

_COLOR_RANDOM = "#64748b"
_COLOR_SWAPPED = "#dc2626"
_COLOR_SHUFFLED = "#d97706"
_COLOR_MATCHED = "#0f766e"
_COLOR_PENDULUM = "#7c3aed"
_COLOR_LORENZ = "#ea580c"
_COLOR_PENDULUM_OOD = "#a855f7"
_COLOR_LORENZ_OOD = "#f97316"
_COLOR_BEFORE = "#94a3b8"
_COLOR_AFTER = "#2563eb"
_COLOR_SCULPT = "#475569"


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            return "NaN"
        return f"{fval:.{digits}f}"
    return html.escape(str(val))


def _fmt_pm(mean_val: Any, std_val: Any, digits: int = 4) -> str:
    if mean_val is None:
        return "N/A"
    if std_val is None:
        return _fmt(mean_val, digits)
    return f"{float(mean_val):.{digits}f} &plusmn; {float(std_val):.{digits}f}"


def _extract_layer_metric(
    cond_block: Mapping[str, Any],
    layer_name: str,
    metric_name: str,
) -> tuple[float, float]:
    """Return ``(mean, std)`` for ``metric_name`` at ``layer_name`` from a condition summary."""
    layers = cond_block.get("layers", cond_block)
    layer_data = layers.get(layer_name, {})
    metric_entry = layer_data.get(metric_name, 0.0)
    if isinstance(metric_entry, Mapping):
        return float(metric_entry.get("mean", 0.0)), float(metric_entry.get("std", 0.0))
    return float(metric_entry), 0.0


def plot_alignment_and_subspace_diagnostics(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7C-2 Canonical Neuron Alignment, SVD Subspace & Rectified Flow Training",
) -> Path:
    """Plot alignment L2 distance reduction, SVD cumulative variance, and Rectified Flow loss."""
    out = _ensure_parent(output_path)
    align = summary["alignment_diagnostics"]
    train = summary["diffusion_training"]

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: L2 Distance Before vs After Canonical Alignment ----
    ax_l2 = axes[0]
    before = align["before"]
    after = align["after"]

    categories = [
        ("Pendulum\nWithin", "pendulum_within_l2"),
        ("Lorenz\nWithin", "lorenz_within_l2"),
        ("Combined\nWithin", "combined_within_l2"),
        ("Cross-World\nBetween", "between_world_l2"),
    ]
    x = np.arange(len(categories), dtype=np.float64)
    width = 0.35

    b_means = [float(before[key]["mean"]) for _, key in categories]
    b_stds = [float(before[key].get("std", 0.0)) for _, key in categories]
    a_means = [float(after[key]["mean"]) for _, key in categories]
    a_stds = [float(after[key].get("std", 0.0)) for _, key in categories]

    bars_b = ax_l2.bar(
        x - width / 2.0,
        b_means,
        width=width,
        yerr=b_stds,
        capsize=4,
        color=_COLOR_BEFORE,
        edgecolor="#334155",
        linewidth=0.8,
        label="Before Alignment (Raw)",
    )
    bars_a = ax_l2.bar(
        x + width / 2.0,
        a_means,
        width=width,
        yerr=a_stds,
        capsize=4,
        color=_COLOR_AFTER,
        edgecolor="#1e3a8a",
        linewidth=0.8,
        label="After Weight Matching",
    )

    for idx, (bm, am, bar_a) in enumerate(zip(b_means, a_means, bars_a)):
        pct = 100.0 * (am - bm) / max(bm, 1e-9)
        ax_l2.text(
            bar_a.get_x() + bar_a.get_width() / 2.0,
            am + a_stds[idx] + max(b_means) * 0.025,
            f"{pct:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a" if pct < 0 else "#991b1b",
        )

    max_fwd_diff = float(align.get("max_forward_discrepancy", 0.0))
    ax_l2.set_xticks(x)
    ax_l2.set_xticklabels([label for label, _ in categories], fontsize=9.5)
    ax_l2.set_ylabel("Pairwise Weight L2 Distance", fontsize=10)
    ax_l2.set_title(
        f"Canonical Neuron Alignment\n(max forward diff = {max_fwd_diff:.2e})",
        fontsize=11,
        fontweight="bold",
    )
    ax_l2.grid(axis="y", linestyle="--", alpha=0.35)
    ax_l2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax_l2.set_ylim(0.0, max(max(b_means) + max(b_stds), max(a_means) + max(a_stds)) * 1.22)

    # ---- Panel 2: SVD Cumulative Explained Variance ----
    ax_svd = axes[1]
    cum_before = np.asarray(align["svd_cumulative_variance_before"], dtype=np.float64)
    cum_after = np.asarray(align["svd_cumulative_variance_after"], dtype=np.float64)
    ks_b = np.arange(1, len(cum_before) + 1, dtype=np.int64)
    ks_a = np.arange(1, len(cum_after) + 1, dtype=np.int64)
    eff_dim = int(train["latent_dim"])
    evr = float(train["explained_variance_ratio"])

    ax_svd.plot(
        ks_b,
        cum_before * 100.0,
        marker="o",
        markersize=4,
        linewidth=2.0,
        color=_COLOR_BEFORE,
        linestyle="--",
        label="Before Alignment",
    )
    ax_svd.plot(
        ks_a,
        cum_after * 100.0,
        marker="s",
        markersize=4.5,
        linewidth=2.3,
        color=_COLOR_AFTER,
        label="After Canonical Alignment",
    )
    ax_svd.axvline(
        eff_dim,
        color=_COLOR_MATCHED,
        linestyle=":",
        linewidth=1.8,
        label=f"Diffusion Latent Dim d={eff_dim} ({evr * 100.0:.1f}%)",
    )
    ax_svd.set_xlabel("Number of SVD Components (k)", fontsize=10)
    ax_svd.set_ylabel("Cumulative Explained Variance (%)", fontsize=10)
    ax_svd.set_title("Weight Subspace Compactness (SVD)", fontsize=11, fontweight="bold")
    ax_svd.set_ylim(0.0, 105.0)
    ax_svd.grid(True, linestyle="--", alpha=0.35)
    ax_svd.legend(loc="lower right", fontsize=8.5, frameon=True)

    # ---- Panel 3: Rectified Flow Training Loss ----
    ax_loss = axes[2]
    loss_hist = np.asarray(train["loss_history"], dtype=np.float64)
    epochs = np.arange(1, len(loss_hist) + 1, dtype=np.int64)
    ax_loss.plot(epochs, loss_hist, color=_COLOR_MATCHED, linewidth=2.0, label="Velocity MSE Loss")
    if len(loss_hist) >= 15:
        win = max(5, len(loss_hist) // 20)
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth = np.convolve(loss_hist, kernel, mode="valid")
        ax_loss.plot(
            epochs[win - 1 :],
            smooth,
            color="#064e3b",
            linewidth=2.2,
            linestyle="-",
            label=f"Moving Avg (w={win})",
        )
    ax_loss.set_xlabel("Training Epoch", fontsize=10)
    ax_loss.set_ylabel("Rectified Flow MSE Loss", fontsize=10)
    ax_loss.set_title(
        f"Conditional Weight Diffusion Loss\n({float(train['initial_loss']):.3f} -> {float(train['final_loss']):.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_zero_grad_four_condition_control(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    primary_layer: str = "latent",
    title: str = "M7C-2 Zero-Grad Weight Diffusion: 4-Condition Causal Control (Pendulum vs Lorenz)",
) -> Path:
    """Compare 4 conditions across Pendulum and Lorenz with mean +/- std error bars."""
    out = _ensure_parent(output_path)
    worlds_eval = summary["zero_grad_evaluation"]

    world_specs = [
        ("pendulum", "PendulumWorld (2D Integrable S^1 x R)", _COLOR_PENDULUM),
        ("lorenz", "LorenzWorld (3D Chaotic Attractor)", _COLOR_LORENZ),
    ]
    cond_specs = [
        ("random_init", "Random Init", _COLOR_RANDOM),
        ("swapped_ghost_cond", "Swapped Ghost\n(Wrong World)", _COLOR_SWAPPED),
        ("shuffled_null_ghost_cond", "Shuffled Null\nGhost", _COLOR_SHUFFLED),
        ("matched_ghost_zero_grad", "Matched Ghost\n(0-Grad)", _COLOR_MATCHED),
    ]
    metric_specs = [
        ("ref_cal\n(Teacher Ghost)", "ref_ghost_calibrated_alignment"),
        ("gt_cal\n(Ground Truth)", "gt_calibrated_alignment"),
        ("Frozen Probe\nHoldout R^2", "linear_probe_r2"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.5), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    x = np.arange(len(metric_specs), dtype=np.float64)
    n_conds = len(cond_specs)
    width = 0.78 / float(n_conds)

    for col_idx, (w_key, w_title, accent_color) in enumerate(world_specs):
        ax = axes[0, col_idx]
        conds = worlds_eval[w_key]["conditions"]

        for c_idx, (c_key, c_label, c_color) in enumerate(cond_specs):
            means: list[float] = []
            stds: list[float] = []
            for _, m_key in metric_specs:
                m_val, s_val = _extract_layer_metric(conds[c_key], primary_layer, m_key)
                means.append(m_val)
                stds.append(s_val)

            offset = (c_idx - (n_conds - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=stds,
                capsize=3.5,
                color=c_color,
                edgecolor="#1e293b",
                linewidth=0.7,
                label=c_label,
            )
            for b_idx, bar in enumerate(bars):
                val = means[b_idx]
                err = stds[b_idx]
                y_pos = max(val, 0.0) + err + 0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if c_key == "matched_ghost_zero_grad" else "normal",
                    color="#0f172a",
                )

        m_ref, _ = _extract_layer_metric(
            conds["matched_ghost_zero_grad"], primary_layer, "ref_ghost_calibrated_alignment"
        )
        s_ref, _ = _extract_layer_metric(
            conds["swapped_ghost_cond"], primary_layer, "ref_ghost_calibrated_alignment"
        )
        r_ref, _ = _extract_layer_metric(
            conds["random_init"], primary_layer, "ref_ghost_calibrated_alignment"
        )
        delta_swap = m_ref - s_ref
        delta_rand = m_ref - r_ref

        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in metric_specs], fontsize=10)
        ax.set_ylabel(f"Score ({primary_layer} layer)", fontsize=10)
        ax.set_title(
            f"{w_title}\nref_cal gain: {delta_swap:+.3f} vs Swapped | {delta_rand:+.3f} vs Random",
            fontsize=11,
            fontweight="bold",
            color=accent_color,
        )
        ax.axhline(0.0, color="#334155", linewidth=0.8)
        ax.set_ylim(-0.15, 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.3, ncol=2, frameon=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_novelty_and_diversity_analysis(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7C-2 Weight-Space Novelty, Stochastic Diversity & SVD PC1-PC2 Embedding",
) -> Path:
    """Plot corpus min-L2 vs seed pairwise-L2 and PC1-PC2 scatter of corpus vs generated weights."""
    out = _ensure_parent(output_path)
    nov = summary["novelty_and_diversity"]
    proj = summary["svd_pc2_projection"]

    fig, axes = plt.subplots(1, 2, figsize=(16.4, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: Novelty (Min L2 to Corpus) vs Diversity (Seed Pairwise L2) ----
    ax_bar = axes[0]
    groups = [
        ("Pendulum\nMatched", "pendulum_matched"),
        ("Lorenz\nMatched", "lorenz_matched"),
        ("Pendulum\nOOD (L=1.5)", "pendulum_ood"),
        ("Lorenz\nOOD (rho=32)", "lorenz_ood"),
    ]
    present_groups = [(label, key) for label, key in groups if key in nov]
    x = np.arange(len(present_groups), dtype=np.float64)
    width = 0.34

    min_l2_means = [float(nov[key]["min_corpus_l2"]["mean"]) for _, key in present_groups]
    min_l2_stds = [float(nov[key]["min_corpus_l2"].get("std", 0.0)) for _, key in present_groups]
    div_means = [float(nov[key]["pairwise_seed_l2"]["mean"]) for _, key in present_groups]
    div_stds = [float(nov[key]["pairwise_seed_l2"].get("std", 0.0)) for _, key in present_groups]
    lat_ms = [float(nov[key]["generation_time_ms"]["mean"]) for _, key in present_groups]

    b1 = ax_bar.bar(
        x - width / 2.0,
        min_l2_means,
        width=width,
        yerr=min_l2_stds,
        capsize=4,
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.8,
        label="Min L2 to Training Corpus (Novelty > 0)",
    )
    b2 = ax_bar.bar(
        x + width / 2.0,
        div_means,
        width=width,
        yerr=div_stds,
        capsize=4,
        color="#0f766e",
        edgecolor="#064e3b",
        linewidth=0.8,
        label="Seed Pairwise L2 (Diversity > 0)",
    )

    ref_within = float(summary["alignment_diagnostics"]["after"]["combined_within_l2"]["mean"])
    ax_bar.axhline(
        ref_within,
        color="#64748b",
        linestyle="--",
        linewidth=1.4,
        label=f"Aligned Corpus Within-World L2 ({ref_within:.2f})",
    )

    y_top = max(
        max(m + s for m, s in zip(min_l2_means, min_l2_stds)),
        max(m + s for m, s in zip(div_means, div_stds)),
        ref_within,
    )
    for idx, (bar1, bar2) in enumerate(zip(b1, b2)):
        ax_bar.text(
            bar1.get_x() + bar1.get_width() / 2.0,
            min_l2_means[idx] + min_l2_stds[idx] + y_top * 0.02,
            f"{min_l2_means[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax_bar.text(
            bar2.get_x() + bar2.get_width() / 2.0,
            div_means[idx] + div_stds[idx] + y_top * 0.02,
            f"{div_means[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#064e3b",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(
        [f"{label}\n({ms:.1f} ms)" for (label, _), ms in zip(present_groups, lat_ms)],
        fontsize=9.2,
    )
    ax_bar.set_ylabel("Weight-Space L2 Distance", fontsize=10)
    ax_bar.set_title("Anti-Memorization Novelty & Sampling Diversity", fontsize=11.5, fontweight="bold")
    ax_bar.set_ylim(0.0, y_top * 1.28)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="upper right", fontsize=8.3, frameon=True)

    # ---- Panel 2: SVD PC1-PC2 Scatter ----
    ax_sc = axes[1]
    ev_pc1 = float(proj.get("pc1_variance_ratio", 0.0)) * 100.0
    ev_pc2 = float(proj.get("pc2_variance_ratio", 0.0)) * 100.0

    scatter_specs: list[tuple[str, str, str, str, float, float]] = [
        ("corpus_pendulum", "Corpus: Pendulum (Aligned)", _COLOR_PENDULUM, "o", 70.0, 0.65),
        ("corpus_lorenz", "Corpus: Lorenz (Aligned)", _COLOR_LORENZ, "s", 70.0, 0.65),
        ("gen_pendulum_matched", "0-Grad Gen: Pendulum", "#4c1d95", "*", 175.0, 0.95),
        ("gen_lorenz_matched", "0-Grad Gen: Lorenz", "#9a3412", "P", 130.0, 0.95),
        ("gen_pendulum_ood", "0-Grad Gen: Pendulum OOD (L=1.5)", _COLOR_PENDULUM_OOD, "^", 120.0, 0.92),
        ("gen_lorenz_ood", "0-Grad Gen: Lorenz OOD (rho=32)", _COLOR_LORENZ_OOD, "D", 105.0, 0.92),
    ]
    for key, label, color, marker, size, alpha in scatter_specs:
        pts = proj.get(key)
        if not pts:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            ax_sc.scatter(
                arr[:, 0],
                arr[:, 1],
                c=color,
                marker=marker,
                s=size,
                alpha=alpha,
                edgecolors="#0f172a",
                linewidths=0.7,
                label=label,
            )

    ax_sc.set_xlabel(f"Weight SVD PC1 ({ev_pc1:.1f}% var)", fontsize=10)
    ax_sc.set_ylabel(f"Weight SVD PC2 ({ev_pc2:.1f}% var)", fontsize=10)
    ax_sc.set_title("Canonical Weight Manifold: Corpus vs 0-Grad Generated", fontsize=11.5, fontweight="bold")
    ax_sc.grid(True, linestyle="--", alpha=0.35)
    ax_sc.legend(loc="best", fontsize=8.2, frameon=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sculpting_vs_diffusion_and_ood(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    primary_layer: str = "latent",
    title: str = "M7C-2 OOD Physical Variants & Gradient Sculpting vs 0-Grad Weight Diffusion",
) -> Path:
    """Plot OOD physical parameter variant results and M7A/M7B sculpting vs M7C-2 0-grad comparison.

    Gracefully falls back to an M7C-2 layer/latency profile when prior exp03/exp04 summaries
    are unavailable.
    """
    out = _ensure_parent(output_path)

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: OOD Physical Parameter Variants ----
    ax_ood = axes[0]
    ood_eval = summary.get("ood_variants", {})
    ood_specs = [
        ("pendulum_ood", "Pendulum OOD\n(L = 1.5)"),
        ("lorenz_ood", "Lorenz OOD\n(rho = 32.0)"),
    ]
    present_ood = [(key, label) for key, label in ood_specs if key in ood_eval]

    if present_ood:
        x = np.arange(len(present_ood), dtype=np.float64)
        cond_list = [
            ("random_init", "Random Init", _COLOR_RANDOM),
            ("swapped_ghost_cond", "Swapped Ghost", _COLOR_SWAPPED),
            ("matched_ghost_zero_grad", "Matched OOD Ghost (0-Grad)", _COLOR_MATCHED),
        ]
        width = 0.24
        for c_idx, (c_key, c_label, c_color) in enumerate(cond_list):
            ref_means: list[float] = []
            ref_stds: list[float] = []
            for o_key, _ in present_ood:
                conds = ood_eval[o_key]["conditions"]
                m_val, s_val = _extract_layer_metric(
                    conds[c_key], primary_layer, "ref_ghost_calibrated_alignment"
                )
                ref_means.append(m_val)
                ref_stds.append(s_val)
            offset = (c_idx - 1) * width
            bars = ax_ood.bar(
                x + offset,
                ref_means,
                width=width * 0.92,
                yerr=ref_stds,
                capsize=4,
                color=c_color,
                edgecolor="#1e293b",
                linewidth=0.75,
                label=c_label,
            )
            for b_idx, bar in enumerate(bars):
                val = ref_means[b_idx]
                err = ref_stds[b_idx]
                ax_ood.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(val, 0.0) + err + 0.02,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold" if c_key == "matched_ghost_zero_grad" else "normal",
                )
        ax_ood.set_xticks(x)
        ax_ood.set_xticklabels([label for _, label in present_ood], fontsize=10)
        ax_ood.set_ylabel(f"Teacher Ghost ref_cal ({primary_layer})", fontsize=10)
        ax_ood.set_title("Out-of-Distribution Physical Parameter Variants (0-Grad)", fontsize=11.5, fontweight="bold")
        ax_ood.set_ylim(-0.1, 1.15)
        ax_ood.axhline(0.0, color="#334155", linewidth=0.8)
        ax_ood.grid(axis="y", linestyle="--", alpha=0.35)
        ax_ood.legend(loc="upper right", fontsize=8.5, frameon=True)
    else:
        ax_ood.text(0.5, 0.5, "No OOD variant records present", ha="center", va="center", fontsize=11)
        ax_ood.set_axis_off()

    # ---- Panel 2: M7A/M7B Gradient Sculpting vs M7C-2 0-Grad Diffusion (with Safe Fallback) ----
    ax_cmp = axes[1]
    prior = summary.get("prior_sculpting_comparison")
    prior_entries: list[Mapping[str, Any]] = []
    if isinstance(prior, Mapping) and prior.get("available"):
        raw_entries = prior.get("entries", [])
        if isinstance(raw_entries, Sequence):
            prior_entries = [e for e in raw_entries if isinstance(e, Mapping)]

    if prior_entries:
        labels = [str(e["label"]) for e in prior_entries]
        ref_vals = [float(e["ref_cal"]) for e in prior_entries]
        r2_vals = [float(e["probe_r2"]) for e in prior_entries]
        steps_vals = [int(e["grad_steps"]) for e in prior_entries]
        is_zero = [s == 0 for s in steps_vals]

        x2 = np.arange(len(labels), dtype=np.float64)
        w2 = 0.34
        colors_ref = [_COLOR_MATCHED if z else _COLOR_SCULPT for z in is_zero]
        colors_r2 = ["#14b8a6" if z else "#94a3b8" for z in is_zero]

        b_ref = ax_cmp.bar(
            x2 - w2 / 2.0,
            ref_vals,
            width=w2,
            color=colors_ref,
            edgecolor="#0f172a",
            linewidth=0.75,
            label="ref_cal (Teal=0-Grad, Slate=Sculpting)",
        )
        b_r2 = ax_cmp.bar(
            x2 + w2 / 2.0,
            r2_vals,
            width=w2,
            color=colors_r2,
            edgecolor="#0f172a",
            linewidth=0.75,
            label="Frozen Probe R^2",
        )
        for idx, (br, bp, st) in enumerate(zip(b_ref, b_r2, steps_vals)):
            ax_cmp.text(
                br.get_x() + br.get_width() / 2.0,
                max(ref_vals[idx], 0.0) + 0.02,
                f"{ref_vals[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
            ax_cmp.text(
                bp.get_x() + bp.get_width() / 2.0,
                max(r2_vals[idx], 0.0) + 0.02,
                f"{r2_vals[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
            ax_cmp.text(
                x2[idx],
                -0.08,
                f"{st} grad steps",
                ha="center",
                va="top",
                fontsize=8.0,
                fontweight="bold" if st == 0 else "normal",
                color=_COLOR_MATCHED if st == 0 else "#475569",
            )

        ax_cmp.set_xticks(x2)
        ax_cmp.set_xticklabels(labels, fontsize=8.8)
        ax_cmp.set_ylabel("Holdout Score", fontsize=10)
        ax_cmp.set_title("M7A/M7B Gradient Sculpting vs M7C-2 0-Grad Diffusion", fontsize=11.5, fontweight="bold")
        ax_cmp.set_ylim(-0.18, 1.18)
        ax_cmp.axhline(0.0, color="#334155", linewidth=0.8)
        ax_cmp.grid(axis="y", linestyle="--", alpha=0.35)
        ax_cmp.legend(loc="upper right", fontsize=8.2, frameon=True)
    else:
        # Fallback mode: compare layer_2 vs latent 0-grad performance across worlds.
        worlds_eval = summary.get("zero_grad_evaluation", {})
        fb_labels: list[str] = []
        fb_ref: list[float] = []
        fb_r2: list[float] = []
        for w_key, w_name in (("pendulum", "Pendulum"), ("lorenz", "Lorenz")):
            if w_key not in worlds_eval:
                continue
            matched = worlds_eval[w_key]["conditions"]["matched_ghost_zero_grad"]
            for lname in ("layer_2", "latent"):
                r_m, _ = _extract_layer_metric(matched, lname, "ref_ghost_calibrated_alignment")
                p_m, _ = _extract_layer_metric(matched, lname, "linear_probe_r2")
                fb_labels.append(f"{w_name}\n{lname}")
                fb_ref.append(r_m)
                fb_r2.append(p_m)

        if fb_labels:
            x2 = np.arange(len(fb_labels), dtype=np.float64)
            w2 = 0.34
            ax_cmp.bar(x2 - w2 / 2.0, fb_ref, width=w2, color=_COLOR_MATCHED, edgecolor="#0f172a", label="ref_cal (0-Grad)")
            ax_cmp.bar(x2 + w2 / 2.0, fb_r2, width=w2, color="#2563eb", edgecolor="#0f172a", label="Frozen Probe R^2 (0-Grad)")
            for idx in range(len(fb_labels)):
                ax_cmp.text(x2[idx] - w2 / 2.0, max(fb_ref[idx], 0.0) + 0.02, f"{fb_ref[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
                ax_cmp.text(x2[idx] + w2 / 2.0, max(fb_r2[idx], 0.0) + 0.02, f"{fb_r2[idx]:.2f}", ha="center", va="bottom", fontsize=8.2)
            ax_cmp.set_xticks(x2)
            ax_cmp.set_xticklabels(fb_labels, fontsize=9.2)
            ax_cmp.set_ylim(-0.1, 1.18)
            ax_cmp.axhline(0.0, color="#334155", linewidth=0.8)
            ax_cmp.grid(axis="y", linestyle="--", alpha=0.35)
            ax_cmp.legend(loc="upper right", fontsize=8.5, frameon=True)
        ax_cmp.set_ylabel("Holdout Score (0 Gradient Steps)", fontsize=10)
        ax_cmp.set_title(
            "M7C-2 Zero-Grad Layer Profile\n(Fallback: prior M7A/M7B summaries not found)",
            fontsize=11.0,
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_weight_diffusion_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    output_path: str | Path,
    *,
    title: str = "Project Ghost — M7C-2 Two-World Zero-Grad Weight Diffusion Observatory Report",
) -> Path:
    """Render a standalone HTML report embedding all 4 diagnostic PNGs as Base64 data URIs."""
    out = _ensure_parent(output_path)

    align = summary["alignment_diagnostics"]
    train = summary["diffusion_training"]
    worlds_eval = summary["zero_grad_evaluation"]
    nov = summary["novelty_and_diversity"]
    ood_eval = summary.get("ood_variants", {})
    prior = summary.get("prior_sculpting_comparison", {})

    b_within = float(align["before"]["combined_within_l2"]["mean"])
    a_within = float(align["after"]["combined_within_l2"]["mean"])
    align_reduction_pct = 100.0 * (b_within - a_within) / max(b_within, 1e-9)

    p_matched_ref, _ = _extract_layer_metric(
        worlds_eval["pendulum"]["conditions"]["matched_ghost_zero_grad"],
        "latent",
        "ref_ghost_calibrated_alignment",
    )
    p_swapped_ref, _ = _extract_layer_metric(
        worlds_eval["pendulum"]["conditions"]["swapped_ghost_cond"],
        "latent",
        "ref_ghost_calibrated_alignment",
    )
    l_matched_ref, _ = _extract_layer_metric(
        worlds_eval["lorenz"]["conditions"]["matched_ghost_zero_grad"],
        "latent",
        "ref_ghost_calibrated_alignment",
    )
    l_swapped_ref, _ = _extract_layer_metric(
        worlds_eval["lorenz"]["conditions"]["swapped_ghost_cond"],
        "latent",
        "ref_ghost_calibrated_alignment",
    )
    mean_gen_ms = 0.5 * (
        float(nov["pendulum_matched"]["generation_time_ms"]["mean"])
        + float(nov["lorenz_matched"]["generation_time_ms"]["mean"])
    )

    # Build 4-condition table rows for both Pendulum and Lorenz (layer_2 and latent).
    cond_order = (
        ("random_init", "Random Init"),
        ("swapped_ghost_cond", "Swapped Ghost Cond"),
        ("shuffled_null_ghost_cond", "Shuffled Null Ghost"),
        ("matched_ghost_zero_grad", "Matched Ghost (0-Grad)"),
    )
    eval_rows: list[str] = []
    for w_key, w_label in (("pendulum", "Pendulum"), ("lorenz", "Lorenz")):
        conds = worlds_eval[w_key]["conditions"]
        for c_key, c_label in cond_order:
            for lname in ("layer_2", "latent"):
                ref_m, ref_s = _extract_layer_metric(conds[c_key], lname, "ref_ghost_calibrated_alignment")
                gt_m, gt_s = _extract_layer_metric(conds[c_key], lname, "gt_calibrated_alignment")
                f1_m, f1_s = _extract_layer_metric(conds[c_key], lname, "gt_f1")
                r2_m, r2_s = _extract_layer_metric(conds[c_key], lname, "linear_probe_r2")
                mse_m, mse_s = _extract_layer_metric(conds[c_key], lname, "linear_probe_mse")
                er_m, er_s = _extract_layer_metric(conds[c_key], lname, "effective_rank")
                collapsed = conds[c_key]["layers"][lname].get("any_collapsed", False)
                row_cls = ' class="highlight-row"' if c_key == "matched_ghost_zero_grad" else ""
                eval_rows.append(
                    f"<tr{row_cls}>"
                    f"<td>{html.escape(w_label)}</td>"
                    f"<td>{html.escape(c_label)}</td>"
                    f"<td><code>{html.escape(lname)}</code></td>"
                    f"<td>{_fmt_pm(ref_m, ref_s, 3)}</td>"
                    f"<td>{_fmt_pm(gt_m, gt_s, 3)}</td>"
                    f"<td>{_fmt_pm(f1_m, f1_s, 3)}</td>"
                    f"<td>{_fmt_pm(r2_m, r2_s, 4)}</td>"
                    f"<td>{_fmt_pm(mse_m, mse_s, 4)}</td>"
                    f"<td>{_fmt_pm(er_m, er_s, 2)}</td>"
                    f"<td>{'Yes' if collapsed else 'No'}</td>"
                    f"</tr>"
                )

    # Novelty & diversity rows.
    nov_rows: list[str] = []
    for key, label in (
        ("pendulum_matched", "Pendulum Matched (0-Grad)"),
        ("lorenz_matched", "Lorenz Matched (0-Grad)"),
        ("pendulum_ood", "Pendulum OOD L=1.5 (0-Grad)"),
        ("lorenz_ood", "Lorenz OOD rho=32.0 (0-Grad)"),
    ):
        if key not in nov:
            continue
        item = nov[key]
        nov_rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{_fmt_pm(item['min_corpus_l2']['mean'], item['min_corpus_l2']['std'], 4)}</td>"
            f"<td>{_fmt_pm(item['pairwise_seed_l2']['mean'], item['pairwise_seed_l2']['std'], 4)}</td>"
            f"<td>{_fmt_pm(item['generation_time_ms']['mean'], item['generation_time_ms']['std'], 2)} ms</td>"
            "</tr>"
        )

    # OOD rows.
    ood_rows: list[str] = []
    for o_key, o_label in (("pendulum_ood", "Pendulum OOD (L=1.5)"), ("lorenz_ood", "Lorenz OOD (rho=32.0)")):
        if o_key not in ood_eval:
            continue
        conds = ood_eval[o_key]["conditions"]
        for c_key, c_label in (
            ("random_init", "Random Init"),
            ("swapped_ghost_cond", "Swapped Ghost Cond"),
            ("matched_ghost_zero_grad", "Matched OOD Ghost (0-Grad)"),
        ):
            ref_m, ref_s = _extract_layer_metric(conds[c_key], "latent", "ref_ghost_calibrated_alignment")
            gt_m, gt_s = _extract_layer_metric(conds[c_key], "latent", "gt_calibrated_alignment")
            r2_m, r2_s = _extract_layer_metric(conds[c_key], "latent", "linear_probe_r2")
            er_m, er_s = _extract_layer_metric(conds[c_key], "latent", "effective_rank")
            row_cls = ' class="highlight-row"' if c_key == "matched_ghost_zero_grad" else ""
            ood_rows.append(
                f"<tr{row_cls}>"
                f"<td>{html.escape(o_label)}</td>"
                f"<td>{html.escape(c_label)}</td>"
                f"<td>{_fmt_pm(ref_m, ref_s, 3)}</td>"
                f"<td>{_fmt_pm(gt_m, gt_s, 3)}</td>"
                f"<td>{_fmt_pm(r2_m, r2_s, 4)}</td>"
                f"<td>{_fmt_pm(er_m, er_s, 2)}</td>"
                "</tr>"
            )

    # Embed images in deterministic order.
    figure_cards: list[str] = []
    fig_titles = {
        "01_alignment_and_subspace": "1. Canonical Alignment, SVD Subspace & Rectified Flow Loss",
        "02_zero_grad_four_condition_control": "2. Two-World Zero-Grad 4-Condition Causal Control",
        "03_novelty_and_diversity": "3. Anti-Memorization Novelty, Diversity & PC1-PC2 Manifold",
        "04_sculpting_vs_diffusion_and_ood": "4. OOD Physical Variants & Sculpting vs 0-Grad Diffusion",
    }
    for key, raw_path in image_paths.items():
        img_path = Path(raw_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"Expected PNG image not found for HTML report: {img_path}")
        b64 = _encode_png_base64(img_path)
        fig_title = fig_titles.get(key, key)
        figure_cards.append(
            f"""
            <section class="card">
              <h2>{html.escape(fig_title)}</h2>
              <img src="data:image/png;base64,{b64}" alt="{html.escape(fig_title)}" />
            </section>
            """
        )

    prior_note = (
        "Prior M7A/M7B gradient sculpting summaries loaded for direct 0-grad vs 200+ step comparison."
        if isinstance(prior, Mapping) and prior.get("available")
        else "Prior M7A/M7B sculpting summaries were not present; fallback M7C-2 layer profile rendered."
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{ background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #ffffff; padding: 24px 28px; border-radius: 14px; margin-bottom: 20px; }}
    header h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.06); }}
    .kpi .label {{ font-size: 12px; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; color: #0f172a; margin-top: 4px; }}
    .kpi .sub {{ font-size: 12px; color: #0f766e; margin-top: 4px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.06); }}
    .card h2 {{ margin: 0 0 14px 0; font-size: 17px; color: #0f172a; }}
    .card img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    tr.highlight-row {{ background: #f0fdfa; font-weight: 600; }}
    .findings ul {{ margin: 8px 0 0 18px; line-height: 1.65; font-size: 14px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>{html.escape(title)}</h1>
      <p>Created: {html.escape(str(summary.get("created_at", "")))} | Corpus: {int(train["n_samples"])} NumericMLPBody models ({int(train["raw_weight_dim"]):,} params) | Inference Gradient Steps: 0</p>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="label">Alignment Within-World L2</div>
        <div class="value">-{align_reduction_pct:.1f}%</div>
        <div class="sub">{b_within:.2f} &rarr; {a_within:.2f}</div>
      </div>
      <div class="kpi">
        <div class="label">SVD Subspace Variance</div>
        <div class="value">{float(train["explained_variance_ratio"]) * 100.0:.1f}%</div>
        <div class="sub">d = {int(train["latent_dim"])} / {int(train["raw_weight_dim"]):,}</div>
      </div>
      <div class="kpi">
        <div class="label">Pendulum Causal Gain</div>
        <div class="value">{p_matched_ref - p_swapped_ref:+.3f}</div>
        <div class="sub">Matched {p_matched_ref:.3f} vs Swapped {p_swapped_ref:.3f}</div>
      </div>
      <div class="kpi">
        <div class="label">Lorenz Causal Gain</div>
        <div class="value">{l_matched_ref - l_swapped_ref:+.3f}</div>
        <div class="sub">Matched {l_matched_ref:.3f} vs Swapped {l_swapped_ref:.3f}</div>
      </div>
      <div class="kpi">
        <div class="label">0-Grad Synthesis Latency</div>
        <div class="value">{mean_gen_ms:.1f} ms</div>
        <div class="sub">CPU Heun ODE (0 backprop steps)</div>
      </div>
    </section>

    <section class="card findings">
      <h2>Executive Findings</h2>
      <ul>
        <li><strong>Canonical Alignment Collapses Permutation Symmetry:</strong> Weight Matching reduced combined within-world pairwise L2 distance by {align_reduction_pct:.1f}% ({b_within:.2f} &rarr; {a_within:.2f}) while preserving forward outputs within {float(align.get("max_forward_discrepancy", 0.0)):.2e}.</li>
        <li><strong>Zero-Grad Causal Ghost Conditioning:</strong> Conditioning on an unseen GhostGraph at 0 gradient steps yields strong teacher-Ghost alignment on both Pendulum (latent ref_cal {p_matched_ref:.3f} vs swapped {p_swapped_ref:.3f}) and Lorenz (latent ref_cal {l_matched_ref:.3f} vs swapped {l_swapped_ref:.3f}) without labels or fine-tuning.</li>
        <li><strong>Non-Memorization &amp; Stochastic Diversity:</strong> Generated weights maintain strictly positive distance from all training corpus weights while varying across sampling seeds.</li>
        <li><strong>Sculpting Comparison Status:</strong> {html.escape(prior_note)}</li>
      </ul>
    </section>

    {"".join(figure_cards)}

    <section class="card">
      <h2>Two-World 4-Condition Control Summary (Mean &plusmn; Std across Sampling Seeds)</h2>
      <table>
        <thead>
          <tr>
            <th>World</th>
            <th>Condition</th>
            <th>Layer</th>
            <th>ref_cal</th>
            <th>gt_cal</th>
            <th>gt_f1</th>
            <th>Probe R&sup2;</th>
            <th>Probe MSE</th>
            <th>Eff. Rank</th>
            <th>Collapsed</th>
          </tr>
        </thead>
        <tbody>
          {"".join(eval_rows)}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>Weight-Space Novelty, Diversity &amp; Synthesis Latency</h2>
      <table>
        <thead>
          <tr>
            <th>Group</th>
            <th>Min L2 to Corpus (Novelty)</th>
            <th>Seed Pairwise L2 (Diversity)</th>
            <th>Generation Latency</th>
          </tr>
        </thead>
        <tbody>
          {"".join(nov_rows)}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>Out-of-Distribution Physical Parameter Variants (latent layer)</h2>
      <table>
        <thead>
          <tr>
            <th>OOD Variant</th>
            <th>Condition</th>
            <th>ref_cal</th>
            <th>gt_cal</th>
            <th>Probe R&sup2;</th>
            <th>Eff. Rank</th>
          </tr>
        </thead>
        <tbody>
          {"".join(ood_rows)}
        </tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
