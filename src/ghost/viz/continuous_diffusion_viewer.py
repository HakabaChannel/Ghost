"""Continuous Weight Diffusion & Rewired-Null (M7C-3) headless visualization (R7C3-3).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (ZERO imports from
``ghost.worlds`` or ``scipy``).
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

_COLOR_RANDOM = "#64748b"
_COLOR_SWAPPED = "#dc2626"
_COLOR_REWIRED = "#d97706"
_COLOR_SHUFFLED = "#9333ea"
_COLOR_MATCHED = "#0f766e"
_COLOR_ORACLE = "#1e293b"
_COLOR_M7C2 = "#94a3b8"
_COLOR_PENDULUM_STAR = "#0284c7"
_COLOR_LORENZ_STAR = "#ea580c"
_COLOR_PENDULUM_EXTRAP = "#0369a1"
_COLOR_LORENZ_EXTRAP = "#9a3412"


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
    layers = cond_block.get("layers", cond_block)
    layer_data = layers.get(layer_name, {})
    metric_entry = layer_data.get(metric_name, 0.0)
    if isinstance(metric_entry, Mapping):
        return float(metric_entry.get("mean", 0.0)), float(metric_entry.get("std", 0.0))
    return float(metric_entry), 0.0


def plot_continuous_manifold_pc12(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7C-3 Continuous Parameter Weight Manifold (SVD PC1-PC2) & Zero-Grad Interpolation Landing",
) -> Path:
    """Plot continuous-parameter corpus weights (color-coded by L and rho) and 0-grad landings."""
    out = _ensure_parent(output_path)
    proj = summary["svd_pc2_projection"]
    align = summary.get("alignment_diagnostics", {})
    prior = summary.get("prior_m7c2_ood_comparison", {})

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: SVD PC1-PC2 Continuous Parameter Manifold ----
    ax = axes[0]
    p_pts = proj.get("corpus_pendulum", [])
    l_pts = proj.get("corpus_lorenz", [])

    if p_pts:
        px = np.array([float(d["pc1"]) for d in p_pts], dtype=np.float64)
        py = np.array([float(d["pc2"]) for d in p_pts], dtype=np.float64)
        p_params = np.array([float(d["param"]) for d in p_pts], dtype=np.float64)
        sc_p = ax.scatter(
            px,
            py,
            c=p_params,
            cmap="winter",
            s=72,
            alpha=0.88,
            edgecolors="#0f172a",
            linewidths=0.6,
            marker="o",
            label="Pendulum corpus (L)",
            zorder=3,
        )
        cbar_p = fig.colorbar(sc_p, ax=ax, fraction=0.042, pad=0.02, location="left")
        cbar_p.set_label("Pendulum length L", fontsize=9, fontweight="bold")
        cbar_p.ax.tick_params(labelsize=8)

    if l_pts:
        lx = np.array([float(d["pc1"]) for d in l_pts], dtype=np.float64)
        ly = np.array([float(d["pc2"]) for d in l_pts], dtype=np.float64)
        l_params = np.array([float(d["param"]) for d in l_pts], dtype=np.float64)
        sc_l = ax.scatter(
            lx,
            ly,
            c=l_params,
            cmap="autumn_r",
            s=78,
            alpha=0.88,
            edgecolors="#0f172a",
            linewidths=0.6,
            marker="s",
            label="Lorenz corpus (rho)",
            zorder=3,
        )
        cbar_l = fig.colorbar(sc_l, ax=ax, fraction=0.042, pad=0.02, location="right")
        cbar_l.set_label("Lorenz rho", fontsize=9, fontweight="bold")
        cbar_l.ax.tick_params(labelsize=8)

    gen_p_interp = np.asarray(proj.get("gen_pendulum_interp", []), dtype=np.float64)
    if gen_p_interp.size > 0:
        ax.scatter(
            gen_p_interp[:, 0],
            gen_p_interp[:, 1],
            c=_COLOR_PENDULUM_STAR,
            marker="*",
            s=230,
            edgecolors="#0f172a",
            linewidths=0.9,
            label="0-Grad Interp Pendulum (L=1.5)",
            zorder=5,
        )

    gen_l_interp = np.asarray(proj.get("gen_lorenz_interp", []), dtype=np.float64)
    if gen_l_interp.size > 0:
        ax.scatter(
            gen_l_interp[:, 0],
            gen_l_interp[:, 1],
            c=_COLOR_LORENZ_STAR,
            marker="*",
            s=230,
            edgecolors="#0f172a",
            linewidths=0.9,
            label="0-Grad Interp Lorenz (rho=32.0)",
            zorder=5,
        )

    gen_p_extrap = np.asarray(proj.get("gen_pendulum_extrap", []), dtype=np.float64)
    if gen_p_extrap.size > 0:
        ax.scatter(
            gen_p_extrap[:, 0],
            gen_p_extrap[:, 1],
            c=_COLOR_PENDULUM_EXTRAP,
            marker="D",
            s=90,
            edgecolors="white",
            linewidths=0.9,
            label="0-Grad Extrap Pendulum (L=2.4)",
            zorder=4,
        )

    gen_l_extrap = np.asarray(proj.get("gen_lorenz_extrap", []), dtype=np.float64)
    if gen_l_extrap.size > 0:
        ax.scatter(
            gen_l_extrap[:, 0],
            gen_l_extrap[:, 1],
            c=_COLOR_LORENZ_EXTRAP,
            marker="D",
            s=90,
            edgecolors="white",
            linewidths=0.9,
            label="0-Grad Extrap Lorenz (rho=41.0)",
            zorder=4,
        )

    pc1_pct = float(proj.get("pc1_variance_ratio", 0.0)) * 100.0
    pc2_pct = float(proj.get("pc2_variance_ratio", 0.0)) * 100.0
    ax.set_xlabel(f"Weight SVD PC1 ({pc1_pct:.1f}% var)", fontsize=10, fontweight="bold")
    ax.set_ylabel(f"Weight SVD PC2 ({pc2_pct:.1f}% var)", fontsize=10, fontweight="bold")
    ax.set_title("Canonical Aligned Weight Space (PC1 vs PC2)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel 2: M7C-2 OOD Reversal vs M7C-3 Continuous Interp (or Alignment Subspace Fallback) ----
    ax2 = axes[1]
    if isinstance(prior, Mapping) and prior.get("available"):
        p_cmp = prior.get("pendulum_L1p5", {})
        l_cmp = prior.get("lorenz_rho32", {})
        labels = [
            "Pendulum L=1.5\nM7C-2 (2-pt OOD)",
            "Pendulum L=1.5\nM7C-3 (Interp)",
            "Lorenz rho=32\nM7C-2 (2-pt OOD)",
            "Lorenz rho=32\nM7C-3 (Interp)",
        ]
        matched_vals = [
            float(p_cmp.get("m7c2_matched", 0.0)),
            float(p_cmp.get("m7c3_matched", 0.0)),
            float(l_cmp.get("m7c2_matched", 0.0)),
            float(l_cmp.get("m7c3_matched", 0.0)),
        ]
        swapped_vals = [
            float(p_cmp.get("m7c2_swapped", 0.0)),
            float(p_cmp.get("m7c3_swapped", 0.0)),
            float(l_cmp.get("m7c2_swapped", 0.0)),
            float(l_cmp.get("m7c3_swapped", 0.0)),
        ]
        x = np.arange(len(labels), dtype=np.float64)
        w = 0.34
        b1 = ax2.bar(
            x - w / 2.0,
            swapped_vals,
            width=w,
            color=_COLOR_SWAPPED,
            alpha=0.85,
            label="Swapped Ghost Cond",
        )
        b2 = ax2.bar(
            x + w / 2.0,
            matched_vals,
            width=w,
            color=[_COLOR_M7C2, _COLOR_MATCHED, _COLOR_M7C2, _COLOR_MATCHED],
            alpha=0.92,
            label="Matched Ghost (0-Grad)",
        )
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9)
        ax2.set_ylim(0.0, max(1.0, max(matched_vals + swapped_vals) + 0.16))
        ax2.set_ylabel("Latent Ref-Ghost Calibrated Alignment", fontsize=10, fontweight="bold")
        ax2.set_title(
            "M7C-2 OOD Reversal -> M7C-3 Continuous Interpolation Recovery",
            fontsize=11.5,
            fontweight="bold",
        )
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

        p_margin_old = float(p_cmp.get("m7c2_matched", 0.0)) - float(p_cmp.get("m7c2_swapped", 0.0))
        p_margin_new = float(p_cmp.get("m7c3_matched", 0.0)) - float(p_cmp.get("m7c3_swapped", 0.0))
        l_margin_old = float(l_cmp.get("m7c2_matched", 0.0)) - float(l_cmp.get("m7c2_swapped", 0.0))
        l_margin_new = float(l_cmp.get("m7c3_matched", 0.0)) - float(l_cmp.get("m7c3_swapped", 0.0))
        note = (
            f"Causal Margin (Matched - Swapped):\n"
            f"  Pendulum L=1.5: {p_margin_old:+.3f} (M7C-2) -> {p_margin_new:+.3f} (M7C-3)\n"
            f"  Lorenz rho=32:  {l_margin_old:+.3f} (M7C-2) -> {l_margin_new:+.3f} (M7C-3)"
        )
        ax2.text(
            0.03,
            0.04,
            note,
            transform=ax2.transAxes,
            fontsize=8.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
    else:
        cum_before = align.get("svd_cumulative_variance_before", [])
        cum_after = align.get("svd_cumulative_variance_after", [])
        ks_b = np.arange(1, len(cum_before) + 1)
        ks_a = np.arange(1, len(cum_after) + 1)
        if len(cum_before) > 0:
            ax2.plot(
                ks_b,
                cum_before,
                marker="o",
                markersize=4,
                color=_COLOR_M7C2,
                linestyle="--",
                label="Before Canonical Alignment",
            )
        if len(cum_after) > 0:
            ax2.plot(
                ks_a,
                cum_after,
                marker="s",
                markersize=4,
                color=_COLOR_MATCHED,
                linewidth=2.0,
                label="After Two-Stage Alignment",
            )
        ax2.set_xlabel("Number of SVD Components", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Cumulative Explained Variance", fontsize=10, fontweight="bold")
        ax2.set_title(
            "Aligned Corpus SVD Spectrum (exp05 prior summary absent)",
            fontsize=11.0,
            fontweight="bold",
        )
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", fontsize=8.8, frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_interp_four_condition_and_rewired_null(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7C-3 Unseen Parameter 0-Grad Interpolation: 4-Condition Causal Control & Rewired Null",
) -> Path:
    """Compare 4 zero-grad conditions (incl. rewired null) + oracle bound on L=1.5 and rho=32.0."""
    out = _ensure_parent(output_path)
    interp = summary["interpolation_evaluation"]
    prior = summary.get("prior_m7c2_ood_comparison", {})

    panels = [
        ("pendulum_L1p5", "Pendulum Unseen Interior Target (L = 1.5)"),
        ("lorenz_rho32", "Lorenz Unseen Interior Target (rho = 32.0)"),
    ]
    cond_specs = [
        ("random_init", "Random\nInit", _COLOR_RANDOM),
        ("swapped_ghost_cond", "Swapped\nGhost", _COLOR_SWAPPED),
        ("rewired_null_ghost_cond", "Rewired Null\n(ER)", _COLOR_REWIRED),
        ("matched_interp_zero_grad", "Matched Interp\n(0-Grad)", _COLOR_MATCHED),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    for ax, (key, panel_title) in zip(axes, panels):
        block = interp[key]
        conds = block["conditions"]
        oracle_block = block.get("corpus_oracle_interp", {})
        oracle_ref, _ = _extract_layer_metric(oracle_block, "latent", "ref_ghost_calibrated_alignment")
        oracle_gt, _ = _extract_layer_metric(oracle_block, "latent", "gt_calibrated_alignment")

        x = np.arange(len(cond_specs), dtype=np.float64)
        w = 0.35

        ref_means = []
        ref_stds = []
        gt_means = []
        gt_stds = []
        colors = []
        labels = []
        for c_key, c_label, c_col in cond_specs:
            rm, rs = _extract_layer_metric(conds[c_key], "latent", "ref_ghost_calibrated_alignment")
            gm, gs = _extract_layer_metric(conds[c_key], "latent", "gt_calibrated_alignment")
            ref_means.append(rm)
            ref_stds.append(rs)
            gt_means.append(gm)
            gt_stds.append(gs)
            colors.append(c_col)
            labels.append(c_label)

        b_ref = ax.bar(
            x - w / 2.0,
            ref_means,
            width=w,
            yerr=ref_stds,
            capsize=4,
            color=colors,
            alpha=0.92,
            edgecolor="#0f172a",
            linewidth=0.7,
            label="Ref-Ghost Calibrated Alignment (latent)",
        )
        b_gt = ax.bar(
            x + w / 2.0,
            gt_means,
            width=w,
            yerr=gt_stds,
            capsize=4,
            color=colors,
            alpha=0.45,
            hatch="//",
            edgecolor="#0f172a",
            linewidth=0.7,
            label="Ground-Truth Calibrated Alignment (latent)",
        )

        for bar in b_ref:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.018,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
        for bar in b_gt:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.018,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#334155",
            )

        ax.axhline(
            oracle_ref,
            color=_COLOR_ORACLE,
            linestyle="--",
            linewidth=1.6,
            label=f"Oracle Interp Ref-Cal ({oracle_ref:.3f})",
        )
        if isinstance(prior, Mapping) and prior.get("available") and key in prior:
            m7c2_m = float(prior[key].get("m7c2_matched", 0.0))
            ax.axhline(
                m7c2_m,
                color=_COLOR_M7C2,
                linestyle=":",
                linewidth=1.5,
                label=f"M7C-2 OOD Matched ({m7c2_m:.3f})",
            )

        recovery = float(block.get("oracle_recovery_ratio_latent", 0.0)) * 100.0
        ymax = max(1.0, max(ref_means + gt_means + [oracle_ref, oracle_gt]) + 0.18)
        ax.set_ylim(0.0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Calibrated Alignment Score (latent)", fontsize=10, fontweight="bold")
        ax.set_title(f"{panel_title}\n(Oracle Recovery: {recovery:.1f}%)", fontsize=11.0, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_condition_space_and_rewired_separation(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7C-3 GhostConditioner Space & Shuffled vs Topology-Destroying Rewired Null Separation",
) -> Path:
    """Plot 2D GhostConditioner projection and orig-vs-null condition-vector L2 separation."""
    out = _ensure_parent(output_path)
    cond_diag = summary["condition_space_diagnostics"]
    sep = cond_diag["null_separation"]
    special = cond_diag.get("special_points", {})

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: 2D SVD Projection of GhostConditioner Space ----
    ax = axes[0]
    p_pts = cond_diag.get("pendulum_corpus_points", [])
    l_pts = cond_diag.get("lorenz_corpus_points", [])

    if p_pts:
        px = np.array([float(d["pc1"]) for d in p_pts], dtype=np.float64)
        py = np.array([float(d["pc2"]) for d in p_pts], dtype=np.float64)
        p_params = np.array([float(d["param"]) for d in p_pts], dtype=np.float64)
        ax.scatter(
            px,
            py,
            c=p_params,
            cmap="winter",
            s=65,
            alpha=0.82,
            edgecolors="#0f172a",
            linewidths=0.5,
            marker="o",
            label="Pendulum corpus Ghost (L)",
            zorder=3,
        )

    if l_pts:
        lx = np.array([float(d["pc1"]) for d in l_pts], dtype=np.float64)
        ly = np.array([float(d["pc2"]) for d in l_pts], dtype=np.float64)
        l_params = np.array([float(d["param"]) for d in l_pts], dtype=np.float64)
        ax.scatter(
            lx,
            ly,
            c=l_params,
            cmap="autumn_r",
            s=68,
            alpha=0.82,
            edgecolors="#0f172a",
            linewidths=0.5,
            marker="s",
            label="Lorenz corpus Ghost (rho)",
            zorder=3,
        )

    marker_specs = [
        ("pendulum_interp_orig", "Pendulum L=1.5 (Orig)", _COLOR_PENDULUM_STAR, "*", 220),
        ("lorenz_interp_orig", "Lorenz rho=32.0 (Orig)", _COLOR_LORENZ_STAR, "*", 220),
        ("pendulum_interp_shuffled", "Pendulum Shuffled Null", _COLOR_SHUFFLED, "^", 105),
        ("lorenz_interp_shuffled", "Lorenz Shuffled Null", _COLOR_SHUFFLED, "v", 105),
        ("pendulum_interp_rewired_er", "Pendulum Rewired Null (ER)", _COLOR_REWIRED, "X", 145),
        ("lorenz_interp_rewired_er", "Lorenz Rewired Null (ER)", _COLOR_SWAPPED, "X", 145),
    ]
    for s_key, s_label, s_col, s_mk, s_sz in marker_specs:
        pt = special.get(s_key)
        if pt is not None and len(pt) == 2:
            ax.scatter(
                [float(pt[0])],
                [float(pt[1])],
                c=s_col,
                marker=s_mk,
                s=s_sz,
                edgecolors="#0f172a",
                linewidths=0.8,
                label=s_label,
                zorder=5,
            )

    pc1_pct = float(cond_diag.get("pc1_variance_ratio", 0.0)) * 100.0
    pc2_pct = float(cond_diag.get("pc2_variance_ratio", 0.0)) * 100.0
    ax.set_xlabel(f"Condition SVD PC1 ({pc1_pct:.1f}% var)", fontsize=10, fontweight="bold")
    ax.set_ylabel(f"Condition SVD PC2 ({pc2_pct:.1f}% var)", fontsize=10, fontweight="bold")
    ax.set_title("GhostConditioner Embedding Space (2D Projection)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # ---- Panel 2: Condition-Space L2 Separation Bar Chart ----
    ax2 = axes[1]
    worlds = [("pendulum_L1p5", "Pendulum L=1.5"), ("lorenz_rho32", "Lorenz rho=32.0")]
    x = np.arange(len(worlds), dtype=np.float64)
    w = 0.24

    shuf_vals = [float(sep[wk]["orig_vs_shuffled_cond_l2"]) for wk, _ in worlds]
    er_vals = [float(sep[wk]["orig_vs_rewired_er_cond_l2"]) for wk, _ in worlds]
    deg_vals = [float(sep[wk]["orig_vs_rewired_deg_cond_l2"]) for wk, _ in worlds]

    b_shuf = ax2.bar(
        x - w,
        shuf_vals,
        width=w,
        color=_COLOR_SHUFFLED,
        alpha=0.85,
        edgecolor="#0f172a",
        linewidth=0.7,
        label="Orig vs Shuffled Null (Isomorphic)",
    )
    b_er = ax2.bar(
        x,
        er_vals,
        width=w,
        color=_COLOR_REWIRED,
        alpha=0.92,
        edgecolor="#0f172a",
        linewidth=0.7,
        label="Orig vs Rewired Null (Erdos-Renyi)",
    )
    b_deg = ax2.bar(
        x + w,
        deg_vals,
        width=w,
        color=_COLOR_MATCHED,
        alpha=0.88,
        edgecolor="#0f172a",
        linewidth=0.7,
        label="Orig vs Rewired Null (Degree-Preserving)",
    )

    for bar in list(b_shuf) + list(b_er) + list(b_deg):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(0.15, h * 0.02),
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in worlds], fontsize=10, fontweight="bold")
    ax2.set_ylabel("Standardized GhostConditioner L2 Distance", fontsize=10, fontweight="bold")
    ax2.set_title("Condition-Vector Separation: Shuffled vs Rewired Null", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0.0, max(1.0, max(shuf_vals + er_vals + deg_vals) * 1.25))
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True)

    p_c_orig = float(sep["pendulum_L1p5"]["clustering_orig"])
    p_c_er = float(sep["pendulum_L1p5"]["clustering_rewired_er"])
    l_c_orig = float(sep["lorenz_rho32"]["clustering_orig"])
    l_c_er = float(sep["lorenz_rho32"]["clustering_rewired_er"])
    clust_note = (
        f"Mean Clustering Coefficient Destruction:\n"
        f"  Pendulum L=1.5: {p_c_orig:.3f} -> {p_c_er:.3f} (ER)\n"
        f"  Lorenz rho=32:  {l_c_orig:.3f} -> {l_c_er:.3f} (ER)"
    )
    ax2.text(
        0.03,
        0.70,
        clust_note,
        transform=ax2.transAxes,
        fontsize=8.4,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fffbeb", "edgecolor": "#f59e0b"},
    )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_continuous_diffusion_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained single-file HTML report with Base64-embedded PNG figures."""
    out = _ensure_parent(output_path)
    cfg = summary.get("config", {})
    align = summary.get("alignment_diagnostics", {})
    interp = summary.get("interpolation_evaluation", {})
    extrap = summary.get("extrapolation_check", {})
    sep = summary.get("condition_space_diagnostics", {}).get("null_separation", {})
    prior = summary.get("prior_m7c2_ood_comparison", {})

    figure_sections: list[str] = []
    for fig_key, fig_path in image_paths.items():
        p = Path(fig_path)
        if not p.is_file():
            continue
        b64 = _encode_png_base64(p)
        title_text = html.escape(fig_key.replace("_", " "))
        figure_sections.append(
            f"""
            <section class="card">
              <h3>{title_text}</h3>
              <img src="data:image/png;base64,{b64}" alt="{title_text}" />
            </section>
            """
        )

    def _cond_rows(world_label: str, block: Mapping[str, Any], matched_key: str) -> str:
        conds = block.get("conditions", {})
        oracle = block.get("corpus_oracle_interp", block.get("corpus_oracle_extrap", {}))
        rows: list[str] = []
        order = [
            ("random_init", "Random Init"),
            ("swapped_ghost_cond", "Swapped Ghost Cond"),
            ("rewired_null_ghost_cond", "Rewired Null (ER)"),
            (matched_key, "Matched Zero-Grad"),
        ]
        for c_key, c_lbl in order:
            if c_key not in conds:
                continue
            rm, rs = _extract_layer_metric(conds[c_key], "latent", "ref_ghost_calibrated_alignment")
            gm, gs = _extract_layer_metric(conds[c_key], "latent", "gt_calibrated_alignment")
            r2m, r2s = _extract_layer_metric(conds[c_key], "latent", "linear_probe_r2")
            er_m, _ = _extract_layer_metric(conds[c_key], "latent", "effective_rank")
            rows.append(
                f"<tr><td>{html.escape(world_label)}</td><td>{html.escape(c_lbl)}</td>"
                f"<td>{_fmt_pm(rm, rs)}</td><td>{_fmt_pm(gm, gs)}</td>"
                f"<td>{_fmt_pm(r2m, r2s)}</td><td>{_fmt(er_m, 2)}</td></tr>"
            )
        if oracle:
            rm, rs = _extract_layer_metric(oracle, "latent", "ref_ghost_calibrated_alignment")
            gm, gs = _extract_layer_metric(oracle, "latent", "gt_calibrated_alignment")
            r2m, r2s = _extract_layer_metric(oracle, "latent", "linear_probe_r2")
            er_m, _ = _extract_layer_metric(oracle, "latent", "effective_rank")
            rows.append(
                f"<tr class='oracle'><td>{html.escape(world_label)}</td><td>Oracle (Supervised)</td>"
                f"<td>{_fmt_pm(rm, rs)}</td><td>{_fmt_pm(gm, gs)}</td>"
                f"<td>{_fmt_pm(r2m, r2s)}</td><td>{_fmt(er_m, 2)}</td></tr>"
            )
        return "\n".join(rows)

    interp_rows = "\n".join(
        [
            _cond_rows("Pendulum L=1.5 (Interp)", interp["pendulum_L1p5"], "matched_interp_zero_grad"),
            _cond_rows("Lorenz rho=32.0 (Interp)", interp["lorenz_rho32"], "matched_interp_zero_grad"),
        ]
    )

    extrap_rows = ""
    if "pendulum_L2p4" in extrap and "lorenz_rho41" in extrap:
        extrap_rows = "\n".join(
            [
                _cond_rows("Pendulum L=2.4 (Extrap)", extrap["pendulum_L2p4"], "matched_extrap_zero_grad"),
                _cond_rows("Lorenz rho=41.0 (Extrap)", extrap["lorenz_rho41"], "matched_extrap_zero_grad"),
            ]
        )

    sep_rows_list: list[str] = []
    for wk, lbl in (("pendulum_L1p5", "Pendulum L=1.5"), ("lorenz_rho32", "Lorenz rho=32.0")):
        if wk in sep:
            s = sep[wk]
            sep_rows_list.append(
                f"<tr><td>{lbl}</td>"
                f"<td>{_fmt(s.get('orig_vs_shuffled_cond_l2'), 4)}</td>"
                f"<td>{_fmt(s.get('orig_vs_rewired_er_cond_l2'), 4)}</td>"
                f"<td>{_fmt(s.get('orig_vs_rewired_deg_cond_l2'), 4)}</td>"
                f"<td>{_fmt(s.get('topo_orig_vs_shuffled_l2'), 4)}</td>"
                f"<td>{_fmt(s.get('topo_orig_vs_rewired_er_l2'), 4)}</td>"
                f"<td>{_fmt(s.get('clustering_orig'), 4)} &rarr; {_fmt(s.get('clustering_rewired_er'), 4)}</td></tr>"
            )
    sep_rows = "\n".join(sep_rows_list)

    prior_html = ""
    if isinstance(prior, Mapping) and prior.get("available"):
        p_c = prior.get("pendulum_L1p5", {})
        l_c = prior.get("lorenz_rho32", {})
        prior_html = f"""
        <section class="card">
          <h2>M7C-2 (2-Point OOD Failure) vs M7C-3 (Continuous Interpolation)</h2>
          <table>
            <thead>
              <tr>
                <th>Target</th>
                <th>M7C-2 Matched</th>
                <th>M7C-2 Swapped</th>
                <th>M7C-3 Matched (0-Grad)</th>
                <th>M7C-3 Swapped</th>
                <th>M7C-3 Rewired Null</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Pendulum L=1.5</td>
                <td>{_fmt(p_c.get('m7c2_matched'), 4)}</td>
                <td>{_fmt(p_c.get('m7c2_swapped'), 4)}</td>
                <td><strong>{_fmt(p_c.get('m7c3_matched'), 4)}</strong></td>
                <td>{_fmt(p_c.get('m7c3_swapped'), 4)}</td>
                <td>{_fmt(p_c.get('m7c3_rewired_null'), 4)}</td>
              </tr>
              <tr>
                <td>Lorenz rho=32.0</td>
                <td>{_fmt(l_c.get('m7c2_matched'), 4)}</td>
                <td>{_fmt(l_c.get('m7c2_swapped'), 4)}</td>
                <td><strong>{_fmt(l_c.get('m7c3_matched'), 4)}</strong></td>
                <td>{_fmt(l_c.get('m7c3_swapped'), 4)}</td>
                <td>{_fmt(l_c.get('m7c3_rewired_null'), 4)}</td>
              </tr>
            </tbody>
          </table>
        </section>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost M7C-3 Continuous Weight Diffusion &amp; Rewired Null Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
    h1 {{ font-size: 1.7rem; margin-bottom: 4px; }}
    h2 {{ font-size: 1.25rem; margin-top: 0; color: #0f766e; }}
    h3 {{ font-size: 1.05rem; margin-top: 0; color: #1e293b; }}
    .meta {{ color: #475569; font-size: 0.92rem; margin-bottom: 20px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05); }}
    img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    tr.oracle {{ background: #f0fdf4; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>Project Ghost M7C-3: Topology-Destroying Rewired Null &amp; Continuous Parameter 0-Grad Interpolation</h1>
  <div class="meta">
    Created: {html.escape(str(summary.get("created_at", "")))} |
    Quick mode: {_fmt(summary.get("quick", False))} |
    Corpus bodies: {_fmt(cfg.get("total_corpus_bodies"))} |
    Params/body: {_fmt(cfg.get("parameter_count"))} |
    Max align forward diff: {_fmt(align.get("max_forward_discrepancy"), 6)}
  </div>

  {prior_html}

  <section class="card">
    <h2>Unseen Interior Interpolation Targets (0 Gradient Steps)</h2>
    <table>
      <thead>
        <tr>
          <th>Target</th><th>Condition</th><th>Latent Ref-Cal</th><th>Latent GT-Cal</th><th>Linear Probe R2</th><th>Eff. Rank</th>
        </tr>
      </thead>
      <tbody>
        {interp_rows}
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>GhostConditioner Separation: Shuffled (Isomorphic) vs Rewired Null</h2>
    <table>
      <thead>
        <tr>
          <th>Target</th>
          <th>Full Cond L2 (Shuffled)</th>
          <th>Full Cond L2 (Rewired ER)</th>
          <th>Full Cond L2 (Rewired Deg)</th>
          <th>Topo-Only L2 (Shuffled)</th>
          <th>Topo-Only L2 (Rewired ER)</th>
          <th>Clustering (Orig &rarr; ER)</th>
        </tr>
      </thead>
      <tbody>
        {sep_rows}
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>Reference Extrapolation Boundary Check (L=2.4 &amp; rho=41.0, Non-Gating)</h2>
    <table>
      <thead>
        <tr>
          <th>Target</th><th>Condition</th><th>Latent Ref-Cal</th><th>Latent GT-Cal</th><th>Linear Probe R2</th><th>Eff. Rank</th>
        </tr>
      </thead>
      <tbody>
        {extrap_rows}
      </tbody>
    </table>
  </section>

  {"".join(figure_sections)}
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
