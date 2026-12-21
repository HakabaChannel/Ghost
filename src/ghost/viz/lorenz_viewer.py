"""Lorenz 3D attractor & cross-world (Pendulum vs Lorenz) visualization engine (M6, R6-2).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (no imports from
``ghost.worlds``).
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
from matplotlib.collections import LineCollection

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import GhostGraph, LocalChart
from ghost.eval.pareto import ParetoSweepResult
from ghost.viz.atlas_viewer import (
    plot_layer_convergence_heatmaps,
    plot_untrained_vs_trained_alignment,
)

_CURVE_STYLES: dict[str, dict[str, Any]] = {
    "mean_weight__mutual_min": {
        "label": "Soft Mean Weight (mutual_min)",
        "color": "#2563eb",
        "linestyle": "-",
        "marker": "o",
    },
    "mean_weight__union_mean": {
        "label": "Soft Mean Weight (union_mean)",
        "color": "#7c3aed",
        "linestyle": "-",
        "marker": "s",
    },
    "agreement_ratio__mutual_min": {
        "label": "Agreement Ratio (mutual_min)",
        "color": "#dc2626",
        "linestyle": "--",
        "marker": "^",
    },
    "agreement_ratio__union_mean": {
        "label": "Agreement Ratio (union_mean)",
        "color": "#d97706",
        "linestyle": "--",
        "marker": "D",
    },
}

_BODY_MARKERS = ("P", "X", "v", "h", "p")
_BODY_COLORS = ("#0f766e", "#be185d", "#4338ca", "#15803d", "#b45309")

_LORENZ_REGIME_COLORS: dict[str, str] = {
    "left_wing": "#2563eb",
    "transition": "#dc2626",
    "right_wing": "#059669",
}
_FALLBACK_REGIME_COLORS = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#7c3aed",
    "#d97706",
    "#0891b2",
)


def _short_body_name(body_id: str) -> str:
    name = body_id
    for prefix in ("lorenz_", "body_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(val: Any, digits: int = 4) -> str:
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return html.escape(str(val))


def plot_lorenz_attractor_ghost_map(
    xyz: np.ndarray,
    regimes: Sequence[str],
    ghost: GhostGraph | None,
    body_charts: Mapping[str, LocalChart],
    output_path: str | Path,
    *,
    title: str = "Lorenz 3D Attractor Consensus Ghost Map (x-z Front & x-y Top)",
) -> Path:
    """Plot 3D attractor points on x-z (front) and x-y (top) planes with Ghost vs single-body edges."""
    out = _ensure_parent(output_path)
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}.")
    n_nodes = pts.shape[0]
    regime_arr = np.asarray([str(r) for r in regimes])
    if regime_arr.shape[0] != n_nodes:
        raise ValueError(
            f"len(regimes) ({regime_arr.shape[0]}) must match xyz rows ({n_nodes})."
        )

    # Collect undirected consensus Ghost edges and mean weights.
    ghost_edges: dict[tuple[int, int], float] = {}
    if ghost is not None:
        edge_weights_map: dict[tuple[int, int], list[float]] = {}
        for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
            u, v = int(u_raw), int(v_raw)
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_weights_map.setdefault(key, []).append(float(w_raw))
        for key, ws in edge_weights_map.items():
            ghost_edges[key] = float(np.mean(ws))

    # Collect single-body-only (non-consensus) undirected edges.
    noise_edges: set[tuple[int, int]] = set()
    for chart in body_charts.values():
        mask = chart_to_adjacency_mask(chart, min_weight=0.0)
        rows, cols = np.nonzero(mask)
        for u_raw, v_raw in zip(rows, cols):
            u, v = int(u_raw), int(v_raw)
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key not in ghost_edges:
                noise_edges.add(key)

    mid_keys = [k for k, w in ghost_edges.items() if w < 0.99]
    full_keys = [k for k, w in ghost_edges.items() if w >= 0.99]
    sorted_noise = sorted(noise_edges)

    projections = [
        ("x-z Plane (Butterfly Front View)", (0, 2), ("x", "z")),
        ("x-y Plane (Top-Down Wing View)", (0, 1), ("x", "y")),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.6), dpi=150)
    fig.patch.set_facecolor("white")

    unique_regimes = sorted(set(regime_arr.tolist()))
    preferred_order = [r for r in ("left_wing", "transition", "right_wing") if r in unique_regimes]
    ordered_regimes = preferred_order + [r for r in unique_regimes if r not in preferred_order]

    for ax_idx, (ax, (panel_title, (d0, d1), (lbl0, lbl1))) in enumerate(zip(axes, projections)):
        coords_2d = pts[:, [d0, d1]]

        if sorted_noise:
            noise_segs = [np.array([coords_2d[u], coords_2d[v]]) for u, v in sorted_noise]
            ax.add_collection(
                LineCollection(
                    noise_segs,
                    colors="#cbd5e1",
                    linewidths=0.45,
                    alpha=0.26,
                    zorder=1,
                    label=f"Single-body only edges ({len(sorted_noise)})",
                )
            )

        if mid_keys:
            mid_segs = [np.array([coords_2d[u], coords_2d[v]]) for u, v in mid_keys]
            ax.add_collection(
                LineCollection(
                    mid_segs,
                    colors="#f97316",
                    linewidths=1.45,
                    alpha=0.72,
                    zorder=2,
                    label=f"Ghost consensus (<100%, n={len(mid_keys)})",
                )
            )

        if full_keys:
            full_segs = [np.array([coords_2d[u], coords_2d[v]]) for u, v in full_keys]
            ax.add_collection(
                LineCollection(
                    full_segs,
                    colors="#b91c1c",
                    linewidths=2.1,
                    alpha=0.88,
                    zorder=3,
                    label=f"Ghost unanimous (100%, n={len(full_keys)})",
                )
            )

        for idx, r_label in enumerate(ordered_regimes):
            mask = regime_arr == r_label
            color = _LORENZ_REGIME_COLORS.get(
                r_label, _FALLBACK_REGIME_COLORS[idx % len(_FALLBACK_REGIME_COLORS)]
            )
            ax.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                s=34,
                c=color,
                edgecolors="white",
                linewidths=0.65,
                zorder=4,
                label=f"Regime: {r_label} (n={int(np.count_nonzero(mask))})",
            )

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel(lbl0, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(lbl1, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax_idx == 0:
            ax.legend(
                loc="lower right",
                fontsize=8.0,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
            )

    fig.suptitle(
        (
            f"{title}\n"
            f"Consensus Ghost Undirected Edges: {len(ghost_edges)}  |  "
            f"Single-Body-Only Edges Filtered: {len(noise_edges)}"
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_lorenz_pareto_and_regime_density(
    sweep_results: Mapping[str, ParetoSweepResult],
    regime_breakdown: Mapping[str, Mapping[str, float]],
    density_stats: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    *,
    hard_consensus_point: Mapping[str, float] | None = None,
    title: str = "Soft Consensus PR Pareto & 3-Regime Local Density Control",
) -> Path:
    """Plot soft-consensus PR Pareto curves (left) and per-regime degree vs 3D k-NN distance (right)."""
    if not sweep_results:
        raise ValueError("sweep_results must be a non-empty mapping.")
    out = _ensure_parent(output_path)

    fig, (ax_pr, ax_reg) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left panel: Soft Consensus PR Pareto Curves + Single Bodies ----
    r_grid = np.linspace(0.01, 1.0, 200)
    for f1_level in (0.2, 0.4, 0.6, 0.8):
        denom = 2.0 * r_grid - f1_level
        valid = denom > 1e-6
        p_curve = np.where(valid, (f1_level * r_grid) / np.where(valid, denom, 1.0), np.nan)
        p_curve = np.where((p_curve >= 0.0) & (p_curve <= 1.0), p_curve, np.nan)
        ax_pr.plot(r_grid, p_curve, color="#cbd5e1", linestyle=":", linewidth=0.9, zorder=1)
        idx_cands = np.flatnonzero(np.isfinite(p_curve) & (r_grid >= 0.82))
        if idx_cands.size > 0:
            idx0 = int(idx_cands[0])
            ax_pr.text(
                float(r_grid[idx0]),
                float(p_curve[idx0]) + 0.012,
                f"F1={f1_level:.1f}",
                fontsize=7.5,
                color="#64748b",
            )

    body_metrics_ref: Mapping[str, Mapping[str, float]] | None = None
    for key, res in sweep_results.items():
        if body_metrics_ref is None:
            body_metrics_ref = res.body_metrics
        style = _CURVE_STYLES.get(
            key,
            {
                "label": f"{res.mode} ({res.symmetrize})",
                "color": "#334155",
                "linestyle": "-",
                "marker": "o",
            },
        )
        active_pts = [pt for pt in res.points if pt.n_edges > 0]
        if active_pts:
            ax_pr.plot(
                [pt.recall for pt in active_pts],
                [pt.precision for pt in active_pts],
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=3.2,
                linewidth=1.8,
                alpha=0.9,
                zorder=3,
            )
        bp = res.best_f1_point
        ax_pr.scatter(
            [bp.recall],
            [bp.precision],
            s=145,
            marker="*",
            color=style["color"],
            edgecolor="#0f172a",
            linewidth=0.85,
            zorder=5,
            label=f"Best ({res.mode}/{res.symmetrize}): F1={bp.f1:.3f}",
        )

    if body_metrics_ref is not None:
        for idx, (bid, bm) in enumerate(body_metrics_ref.items()):
            short_name = _short_body_name(bid)
            ax_pr.scatter(
                [bm["recall"]],
                [bm["precision"]],
                s=120,
                marker=_BODY_MARKERS[idx % len(_BODY_MARKERS)],
                color=_BODY_COLORS[idx % len(_BODY_COLORS)],
                edgecolor="#0f172a",
                linewidth=0.95,
                zorder=6,
                label=f"Body {short_name} (P={bm['precision']:.3f}, R={bm['recall']:.3f}, F1={bm['f1']:.3f})",
            )
            ax_pr.annotate(
                short_name,
                xy=(bm["recall"], bm["precision"]),
                xytext=(6, -10 if idx % 2 == 0 else 7),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=_BODY_COLORS[idx % len(_BODY_COLORS)],
            )

    if hard_consensus_point is not None and hard_consensus_point.get("n_edges", 0) > 0:
        ax_pr.scatter(
            [hard_consensus_point["recall"]],
            [hard_consensus_point["precision"]],
            s=130,
            marker="D",
            facecolors="none",
            edgecolors="#0f172a",
            linewidth=1.8,
            zorder=7,
            label=(
                f"Hard Ghost (P={hard_consensus_point['precision']:.3f}, "
                f"R={hard_consensus_point['recall']:.3f}, F1={hard_consensus_point['f1']:.3f})"
            ),
        )

    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.04)
    ax_pr.set_xlabel("Recall vs Ground-Truth 3D Attractor Chart", fontsize=10, fontweight="bold")
    ax_pr.set_ylabel("Precision vs Ground-Truth 3D Attractor Chart", fontsize=10, fontweight="bold")
    ax_pr.set_title("Soft Consensus PR Pareto Curves vs Single Bodies", fontsize=11.5, fontweight="bold", pad=8)
    ax_pr.grid(True, linestyle="--", alpha=0.35)
    ax_pr.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Right panel: 3-Regime Ghost Mean Degree vs True 3D k-NN Distance r_bar_k ----
    all_regimes = sorted(set(regime_breakdown.keys()) | set(density_stats.keys()))
    preferred = [r for r in ("left_wing", "transition", "right_wing") if r in all_regimes]
    ordered = preferred + [r for r in all_regimes if r not in preferred]

    xr = np.arange(len(ordered), dtype=np.float64)
    width = 0.34

    mean_degs = [float(regime_breakdown.get(r, {}).get("mean_degree", 0.0)) for r in ordered]
    mean_ws = [float(regime_breakdown.get(r, {}).get("mean_agreement_weight", 0.0)) for r in ordered]
    rbar_ks = [float(density_stats.get(r, {}).get("mean_knn_distance", 0.0)) for r in ordered]
    counts = [
        int(regime_breakdown.get(r, density_stats.get(r, {})).get("n_nodes", 0))
        for r in ordered
    ]

    bars_deg = ax_reg.bar(
        xr - width / 2.0,
        mean_degs,
        width,
        label="Ghost Mean Degree",
        color="#2563eb",
        edgecolor="#1e293b",
        linewidth=0.75,
        alpha=0.9,
    )
    deg_max = max(mean_degs + [1.0])
    ax_reg.set_ylim(0.0, deg_max * 1.30)
    ax_reg.set_ylabel("Ghost Mean Undirected Degree", fontsize=10, fontweight="bold", color="#1d4ed8")
    ax_reg.tick_params(axis="y", labelcolor="#1d4ed8")
    ax_reg.set_xticks(xr)
    ax_reg.set_xticklabels(
        [f"{r}\n(n={n}, w={w:.2f})" for r, n, w in zip(ordered, counts, mean_ws)],
        fontsize=9.0,
    )
    ax_reg.grid(axis="y", linestyle=":", alpha=0.45)
    ax_reg.spines["top"].set_visible(False)

    for bar in bars_deg:
        h = bar.get_height()
        ax_reg.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + deg_max * 0.025,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a",
        )

    ax_rbar = ax_reg.twinx()
    bars_rbar = ax_rbar.bar(
        xr + width / 2.0,
        rbar_ks,
        width,
        label=r"True 3D $k$-NN Mean Dist $\bar{r}_k$",
        color="#f97316",
        edgecolor="#1e293b",
        linewidth=0.75,
        alpha=0.88,
    )
    rbar_max = max(rbar_ks + [0.1])
    ax_rbar.set_ylim(0.0, rbar_max * 1.30)
    ax_rbar.set_ylabel(
        r"True 3D $k$-NN Mean Distance $\bar{r}_k$ (Lower = Denser)",
        fontsize=10,
        fontweight="bold",
        color="#c2410c",
    )
    ax_rbar.tick_params(axis="y", labelcolor="#c2410c")
    ax_rbar.spines["top"].set_visible(False)

    for bar in bars_rbar:
        h = bar.get_height()
        ax_rbar.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + rbar_max * 0.025,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#9a3412",
        )

    h1, l1 = ax_reg.get_legend_handles_labels()
    h2, l2 = ax_rbar.get_legend_handles_labels()
    ax_reg.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    ax_reg.set_title(
        r"Regime Consensus Degree vs Local 3D Density ($\bar{r}_k$)",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_cross_world_atlas_comparison(
    lorenz_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
    title: str = "Cross-World Ghost Atlas Comparison: Pendulum (2D Cylinder) vs Lorenz (3D Chaos)",
) -> Path:
    """Compare Normalized Laplacian Spectrum and Ghost structural/purity metrics across two worlds.

    Gracefully falls back to a clean Lorenz-only visualization if ``pendulum_summary`` is ``None``.
    """
    out = _ensure_parent(output_path)

    l_trained = lorenz_summary.get("trained_probe", {})
    l_fp = l_trained.get("fingerprint", {})
    l_gt = l_trained.get("ghost_gt_metrics", {})
    l_spec = [float(v) for v in l_fp.get("laplacian_spectrum", [])]

    has_pendulum = pendulum_summary is not None and bool(pendulum_summary.get("trained_probe"))
    if has_pendulum:
        assert pendulum_summary is not None
        p_trained = pendulum_summary.get("trained_probe", {})
        p_fp = p_trained.get("fingerprint", {})
        p_gt = p_trained.get("ghost_gt_metrics", {})
        p_spec = [float(v) for v in p_fp.get("laplacian_spectrum", [])]
    else:
        p_trained = {}
        p_fp = {}
        p_gt = {}
        p_spec = []

    fig, (ax_spec, ax_bar) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left panel: Normalized Laplacian Spectrum (Top 8 Eigenvalues) ----
    if l_spec:
        idx_l = np.arange(1, len(l_spec) + 1)
        ax_spec.plot(
            idx_l,
            l_spec,
            color="#dc2626",
            marker="s",
            linewidth=2.3,
            markersize=6.5,
            label=f"Lorenz ({lorenz_summary.get('world_id', 'lorenz')})",
            zorder=4,
        )
        for xi, yi in zip(idx_l, l_spec):
            ax_spec.annotate(
                f"{yi:.3f}",
                xy=(xi, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color="#991b1b",
            )

    if has_pendulum and p_spec:
        idx_p = np.arange(1, len(p_spec) + 1)
        ax_spec.plot(
            idx_p,
            p_spec,
            color="#2563eb",
            marker="o",
            linestyle="--",
            linewidth=2.2,
            markersize=6.5,
            label=f"Pendulum ({pendulum_summary.get('world_id', 'pendulum')})",  # type: ignore[union-attr]
            zorder=3,
        )
        for xi, yi in zip(idx_p, p_spec):
            ax_spec.annotate(
                f"{yi:.3f}",
                xy=(xi, yi),
                xytext=(0, -13),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color="#1d4ed8",
            )
    elif not has_pendulum:
        ax_spec.text(
            0.03,
            0.94,
            "Pendulum exp01 summary not provided — showing Lorenz standalone",
            transform=ax_spec.transAxes,
            fontsize=8.5,
            color="#64748b",
            va="top",
        )

    max_len = max(len(l_spec), len(p_spec), 1)
    ax_spec.set_xticks(np.arange(1, max_len + 1))
    ax_spec.set_xlabel("Eigenvalue Index (Smallest to Largest)", fontsize=10, fontweight="bold")
    ax_spec.set_ylabel("Normalized Laplacian Eigenvalue", fontsize=10, fontweight="bold")
    ax_spec.set_title("Ghost Normalized Laplacian Spectrum (Top 8)", fontsize=11.5, fontweight="bold", pad=8)
    all_eigs = l_spec + p_spec
    y_hi = max(all_eigs + [0.05]) * 1.28
    ax_spec.set_ylim(-0.005, y_hi)
    ax_spec.grid(True, linestyle=":", alpha=0.5)
    ax_spec.spines["top"].set_visible(False)
    ax_spec.spines["right"].set_visible(False)
    ax_spec.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")

    # ---- Right panel: Fingerprint, Calibration & Purity Bars ----
    metric_names = [
        "Calibrated\nAlignment",
        "Linear\nCKA",
        "Ghost GT\nPrecision",
        "Ghost GT\nF1",
        "Clustering\nCoeff",
        "Largest\nComp Ratio",
    ]
    l_vals = [
        float(l_trained.get("mean_calibrated_alignment", 0.0)),
        float(l_trained.get("mean_linear_cka", 0.0)),
        float(l_gt.get("precision", 0.0)),
        float(l_gt.get("f1", 0.0)),
        float(l_fp.get("mean_clustering_coeff", 0.0)),
        float(l_fp.get("largest_component_ratio", 0.0)),
    ]

    xb = np.arange(len(metric_names), dtype=np.float64)
    if has_pendulum:
        p_vals = [
            float(p_trained.get("mean_calibrated_alignment", 0.0)),
            float(p_trained.get("mean_linear_cka", 0.0)),
            float(p_gt.get("precision", 0.0)),
            float(p_gt.get("f1", 0.0)),
            float(p_fp.get("mean_clustering_coeff", 0.0)),
            float(p_fp.get("largest_component_ratio", 0.0)),
        ]
        width = 0.36
        bars_p = ax_bar.bar(
            xb - width / 2.0,
            p_vals,
            width,
            label="Pendulum (2D Cylinder)",
            color="#2563eb",
            edgecolor="#1e293b",
            linewidth=0.75,
        )
        bars_l = ax_bar.bar(
            xb + width / 2.0,
            l_vals,
            width,
            label="Lorenz (3D Chaos)",
            color="#dc2626",
            edgecolor="#1e293b",
            linewidth=0.75,
        )
        all_bars = list(bars_p) + list(bars_l)
    else:
        width = 0.48
        bars_l = ax_bar.bar(
            xb,
            l_vals,
            width,
            label="Lorenz (3D Chaos)",
            color="#dc2626",
            edgecolor="#1e293b",
            linewidth=0.75,
        )
        all_bars = list(bars_l)

    for bar in all_bars:
        h = bar.get_height()
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.018,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )

    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(metric_names, fontsize=8.8)
    ax_bar.set_ylim(0.0, 1.15)
    ax_bar.set_ylabel("Score / Ratio [0, 1]", fontsize=10, fontweight="bold")
    ax_bar.set_title(
        "Structural Fingerprint, Alignment & Purity Comparison",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    effective_title = (
        title
        if has_pendulum
        else "Lorenz Ghost Atlas Structural Profile (Standalone — Pendulum Summary Unavailable)"
    )
    fig.suptitle(effective_title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_lorenz_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
) -> Path:
    """Render a self-contained single-file HTML report for exp02 with Base64-embedded PNGs."""
    out = _ensure_parent(output_path)

    untrained = summary.get("untrained_probe", {})
    trained = summary.get("trained_probe", {})
    layer_conv = summary.get("layer_convergence", {})
    holdout = summary.get("holdout_metrics", {})
    regimes = summary.get("regime_breakdown", {})
    density_stats = summary.get("regime_density_stats", {})
    pareto = summary.get("pareto", {})
    fingerprint = trained.get("fingerprint", {})
    registry_entries = summary.get("body_registry_entries", [])

    # 1. Holdout training table rows
    holdout_rows: list[str] = []
    for bid, hm in holdout.items():
        holdout_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{_fmt(hm.get('parameter_count', 0))}</td>"
            f"<td>{_fmt(hm.get('train_time_sec', 0.0), 2)} s</td>"
            f"<td>{_fmt(hm.get('pre_mse', 0.0), 5)}</td>"
            f"<td><strong>{_fmt(hm.get('mse', 0.0), 5)}</strong></td>"
            f"<td><strong>{_fmt(hm.get('r2', 0.0), 4)}</strong></td>"
            "</tr>"
        )

    # 2. Untrained vs Trained alignment rows
    pair_rows: list[str] = []
    t_calibs = trained.get("pairwise_calibrations", {})
    u_calibs = untrained.get("pairwise_calibrations", {})
    t_ckas = trained.get("pairwise_linear_cka", {})
    u_ckas = untrained.get("pairwise_linear_cka", {})
    for pair_key, tc in t_calibs.items():
        uc = u_calibs.get(pair_key, {})
        pair_label = html.escape(pair_key.replace("__vs__", " vs "))
        pair_rows.append(
            "<tr>"
            f"<td>{pair_label}</td>"
            f"<td>{_fmt(u_ckas.get(pair_key, 0.0))}</td>"
            f"<td>{_fmt(t_ckas.get(pair_key, 0.0))}</td>"
            f"<td>{_fmt(uc.get('raw_score', 0.0))}</td>"
            f"<td>{_fmt(tc.get('raw_score', 0.0))}</td>"
            f"<td>{_fmt(uc.get('calibrated_score', 0.0))}</td>"
            f"<td><strong>{_fmt(tc.get('calibrated_score', 0.0))}</strong></td>"
            f"<td>{_fmt(tc.get('p_value', 1.0))}</td>"
            "</tr>"
        )

    # 3. Layer convergence rows
    layer_rows: list[str] = []
    for pair_key, linfo in layer_conv.get("pairs", {}).items():
        pair_label = html.escape(pair_key.replace("__vs__", " vs "))
        bp = linfo.get("best_layer_pair", ["?", "?"])
        layer_rows.append(
            "<tr>"
            f"<td>{pair_label}</td>"
            f"<td><code>{html.escape(str(bp[0]))} &harr; {html.escape(str(bp[1]))}</code></td>"
            f"<td>{_fmt(linfo.get('raw_max', 0.0))}</td>"
            f"<td><strong>{_fmt(linfo.get('calibrated_t_max', 0.0))}</strong></td>"
            f"<td>{_fmt(linfo.get('z_score', 0.0), 2)}</td>"
            f"<td>{_fmt(linfo.get('p_value', 1.0))}</td>"
            "</tr>"
        )

    # 4. Purity & Soft Pareto rows
    pareto_rows: list[str] = []
    for bid, gtm in trained.get("body_gt_metrics", {}).items():
        pareto_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code> (Single Body)</td>"
            "<td>&mdash;</td>"
            f"<td>{_fmt(gtm.get('precision', 0.0))}</td>"
            f"<td>{_fmt(gtm.get('recall', 0.0))}</td>"
            f"<td><strong>{_fmt(gtm.get('f1', 0.0))}</strong></td>"
            f"<td>{_fmt(gtm.get('n_edges', 0))}</td>"
            "</tr>"
        )
    ghost_gt = trained.get("ghost_gt_metrics", {})
    pareto_rows.append(
        "<tr class='highlight-row'>"
        "<td><strong>Hard Consensus Ghost</strong></td>"
        f"<td>{_fmt(summary.get('config', {}).get('min_agreement', 0.67), 2)}</td>"
        f"<td><strong>{_fmt(ghost_gt.get('precision', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('recall', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('f1', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('n_edges', 0))}</strong></td>"
        "</tr>"
    )
    for key, sw in pareto.items():
        bp = sw.get("best_f1_point", {})
        pareto_rows.append(
            "<tr>"
            f"<td><code>{html.escape(key)}</code> (Soft Best F1)</td>"
            f"<td>{_fmt(bp.get('threshold', 0.0), 3)}</td>"
            f"<td>{_fmt(bp.get('precision', 0.0))}</td>"
            f"<td>{_fmt(bp.get('recall', 0.0))}</td>"
            f"<td><strong>{_fmt(bp.get('f1', 0.0))}</strong></td>"
            f"<td>{_fmt(bp.get('n_edges', 0))}</td>"
            "</tr>"
        )

    # 5. Regime density + consensus rows
    regime_rows: list[str] = []
    all_reg_keys = sorted(set(regimes.keys()) | set(density_stats.keys()))
    pref_reg = [r for r in ("left_wing", "transition", "right_wing") if r in all_reg_keys]
    ord_reg = pref_reg + [r for r in all_reg_keys if r not in pref_reg]
    for r_label in ord_reg:
        rs = regimes.get(r_label, {})
        ds = density_stats.get(r_label, {})
        regime_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(r_label)}</strong></td>"
            f"<td>{_fmt(rs.get('n_nodes', ds.get('n_nodes', 0)))}</td>"
            f"<td>{_fmt(ds.get('mean_knn_distance', 0.0), 4)} (med {_fmt(ds.get('median_knn_distance', 0.0), 4)})</td>"
            f"<td>{_fmt(rs.get('mean_degree', 0.0), 3)}</td>"
            f"<td>{_fmt(rs.get('mean_agreement_weight', 0.0), 4)}</td>"
            f"<td>{_fmt(rs.get('isolated_node_ratio', 0.0), 3)}</td>"
            "</tr>"
        )

    # 6. Cross-World Comparison section
    has_pendulum = pendulum_summary is not None and bool(pendulum_summary.get("trained_probe"))
    if has_pendulum:
        assert pendulum_summary is not None
        p_tr = pendulum_summary.get("trained_probe", {})
        p_fp = p_tr.get("fingerprint", {})
        p_gt = p_tr.get("ghost_gt_metrics", {})
        p_spec = ", ".join(f"{float(v):.4f}" for v in p_fp.get("laplacian_spectrum", []))
        l_spec = ", ".join(f"{float(v):.4f}" for v in fingerprint.get("laplacian_spectrum", []))
        cross_world_html = f"""
    <h2>6. Cross-World Atlas Comparison: Pendulum (2D Cylinder) vs Lorenz (3D Chaos)</h2>
    <table>
      <thead>
        <tr>
          <th>Metric</th>
          <th>Pendulum (<code>{html.escape(str(pendulum_summary.get('world_id', 'pendulum_nonlinear_v1')))}</code>)</th>
          <th>Lorenz (<code>{html.escape(str(summary.get('world_id', 'lorenz_attractor_v1')))}</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Mean Calibrated Alignment</td><td>{_fmt(p_tr.get('mean_calibrated_alignment', 0.0))}</td><td><strong>{_fmt(trained.get('mean_calibrated_alignment', 0.0))}</strong></td></tr>
        <tr><td>Mean Linear CKA</td><td>{_fmt(p_tr.get('mean_linear_cka', 0.0))}</td><td><strong>{_fmt(trained.get('mean_linear_cka', 0.0))}</strong></td></tr>
        <tr><td>Ghost GT Precision / Recall / F1</td><td>{_fmt(p_gt.get('precision', 0.0), 3)} / {_fmt(p_gt.get('recall', 0.0), 3)} / {_fmt(p_gt.get('f1', 0.0), 3)}</td><td><strong>{_fmt(ghost_gt.get('precision', 0.0), 3)} / {_fmt(ghost_gt.get('recall', 0.0), 3)} / {_fmt(ghost_gt.get('f1', 0.0), 3)}</strong></td></tr>
        <tr><td>Nodes / Undirected Edges / Density</td><td>{_fmt(p_fp.get('n_nodes', 0))} / {_fmt(p_fp.get('n_edges', 0))} / {_fmt(p_fp.get('density', 0.0))}</td><td>{_fmt(fingerprint.get('n_nodes', 0))} / {_fmt(fingerprint.get('n_edges', 0))} / {_fmt(fingerprint.get('density', 0.0))}</td></tr>
        <tr><td>Mean Degree (&plusmn; Std)</td><td>{_fmt(p_fp.get('mean_degree', 0.0), 3)} &plusmn; {_fmt(p_fp.get('std_degree', 0.0), 3)}</td><td>{_fmt(fingerprint.get('mean_degree', 0.0), 3)} &plusmn; {_fmt(fingerprint.get('std_degree', 0.0), 3)}</td></tr>
        <tr><td>Mean Clustering Coefficient</td><td>{_fmt(p_fp.get('mean_clustering_coeff', 0.0))}</td><td><strong>{_fmt(fingerprint.get('mean_clustering_coeff', 0.0))}</strong></td></tr>
        <tr><td>Connected Components / Largest Ratio</td><td>{_fmt(p_fp.get('n_connected_components', 0))} / {_fmt(p_fp.get('largest_component_ratio', 0.0), 3)}</td><td>{_fmt(fingerprint.get('n_connected_components', 0))} / {_fmt(fingerprint.get('largest_component_ratio', 0.0), 3)}</td></tr>
        <tr><td>Laplacian Spectrum (Top 8)</td><td><code>[{p_spec}]</code></td><td><code>[{l_spec}]</code></td></tr>
      </tbody>
    </table>"""
    else:
        l_spec = ", ".join(f"{float(v):.4f}" for v in fingerprint.get("laplacian_spectrum", []))
        cross_world_html = f"""
    <h2>6. GhostFingerprint (Standalone — Pendulum Summary Not Provided)</h2>
    <table>
      <thead><tr><th>Metric</th><th>Lorenz (<code>{html.escape(str(summary.get('world_id', 'lorenz_attractor_v1')))}</code>)</th></tr></thead>
      <tbody>
        <tr><td>Nodes / Undirected Edges / Density</td><td>{_fmt(fingerprint.get('n_nodes', 0))} / {_fmt(fingerprint.get('n_edges', 0))} / {_fmt(fingerprint.get('density', 0.0))}</td></tr>
        <tr><td>Mean Clustering Coefficient</td><td>{_fmt(fingerprint.get('mean_clustering_coeff', 0.0))}</td></tr>
        <tr><td>Connected Components / Largest Ratio</td><td>{_fmt(fingerprint.get('n_connected_components', 0))} / {_fmt(fingerprint.get('largest_component_ratio', 0.0), 3)}</td></tr>
        <tr><td>Laplacian Spectrum (Top 8)</td><td><code>[{l_spec}]</code></td></tr>
      </tbody>
    </table>"""

    # 7. Body Registry rows
    reg_rows: list[str] = []
    for entry in registry_entries:
        spec = entry.get("body_spec", {})
        metrics = entry.get("metrics", {})
        reg_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(entry.get('entry_id', '')))}</code></td>"
            f"<td><code>{html.escape(str(spec.get('body_id', '')))}</code></td>"
            f"<td>{html.escape(str(spec.get('architecture', '')))}</td>"
            f"<td>{html.escape(str(spec.get('input_modality', '')))}</td>"
            f"<td><code>{html.escape(str(entry.get('weights_path', '')))}</code></td>"
            f"<td>R&sup2;={_fmt(metrics.get('holdout_r2', 0.0), 4)}, MSE={_fmt(metrics.get('holdout_mse', 0.0), 5)}</td>"
            "</tr>"
        )

    # 8. Base64-embedded PNG figures
    figure_blocks: list[str] = []
    for fig_key, fig_path in figure_paths.items():
        b64 = _encode_png_base64(Path(fig_path))
        caption = html.escape(fig_key.replace("_", " ").title())
        figure_blocks.append(
            "<div class='figure-card'>"
            f"<h3>{caption}</h3>"
            f"<img src='data:image/png;base64,{b64}' alt='{caption}' />"
            "</div>"
        )

    world_id = html.escape(str(summary.get("world_id", "lorenz_attractor_v1")))
    created_at = html.escape(str(summary.get("created_at", "")))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost Observatory Report — {world_id}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 0;
      padding: 28px;
      line-height: 1.5;
    }}
    .container {{
      max-width: 1200px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 12px;
      box-shadow: 0 4px 20px rgba(15, 23, 42, 0.08);
      padding: 32px 36px;
    }}
    h1 {{ margin-top: 0; color: #0f172a; font-size: 1.85rem; }}
    h2 {{
      margin-top: 32px;
      border-bottom: 2px solid #e2e8f0;
      padding-bottom: 6px;
      color: #1e293b;
      font-size: 1.25rem;
    }}
    h3 {{ margin: 0 0 10px 0; color: #334155; font-size: 1.05rem; }}
    .meta {{ color: #64748b; font-size: 0.92rem; margin-bottom: 20px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 18px 0 26px 0;
    }}
    .kpi {{
      background: #f1f5f9;
      border-left: 4px solid #dc2626;
      border-radius: 8px;
      padding: 12px 16px;
    }}
    .kpi .label {{ font-size: 0.8rem; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }}
    .kpi .value {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0 22px 0;
      font-size: 0.9rem;
    }}
    th, td {{
      border: 1px solid #e2e8f0;
      padding: 8px 10px;
      text-align: left;
    }}
    th {{ background: #f1f5f9; font-weight: 600; color: #1e293b; }}
    .highlight-row {{ background: #fef2f2; }}
    code {{
      background: #f1f5f9;
      padding: 2px 5px;
      border-radius: 4px;
      font-size: 0.85em;
    }}
    .figure-card {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 22px;
    }}
    .figure-card img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 6px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Project Ghost Phase 2 Observatory Report — Lorenz 3D Chaos</h1>
    <div class="meta">World: <code>{world_id}</code> &middot; Generated: {created_at}</div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Mean Calibrated Alignment</div>
        <div class="value">{_fmt(untrained.get('mean_calibrated_alignment', 0.0), 3)} &rarr; {_fmt(trained.get('mean_calibrated_alignment', 0.0), 3)}</div>
      </div>
      <div class="kpi">
        <div class="label">Mean Linear CKA</div>
        <div class="value">{_fmt(untrained.get('mean_linear_cka', 0.0), 3)} &rarr; {_fmt(trained.get('mean_linear_cka', 0.0), 3)}</div>
      </div>
      <div class="kpi">
        <div class="label">Ghost Undirected Edges</div>
        <div class="value">{_fmt(untrained.get('fingerprint', {}).get('n_edges', 0))} &rarr; {_fmt(fingerprint.get('n_edges', 0))}</div>
      </div>
      <div class="kpi">
        <div class="label">Ghost GT Precision / F1</div>
        <div class="value">{_fmt(ghost_gt.get('precision', 0.0), 3)} / {_fmt(ghost_gt.get('f1', 0.0), 3)}</div>
      </div>
    </div>

    <h2>1. Holdout Training Results (Non-Leaking Split)</h2>
    <table>
      <thead>
        <tr>
          <th>Body ID</th>
          <th>Parameters</th>
          <th>Train Time</th>
          <th>Pre-Train MSE</th>
          <th>Holdout MSE</th>
          <th>Holdout R&sup2;</th>
        </tr>
      </thead>
      <tbody>
        {"".join(holdout_rows)}
      </tbody>
    </table>

    <h2>2. Untrained vs Trained Alignment (CKA vs Null-Calibrated Aristotelian)</h2>
    <table>
      <thead>
        <tr>
          <th>Body Pair</th>
          <th>Untrained CKA</th>
          <th>Trained CKA</th>
          <th>Untrained Raw</th>
          <th>Trained Raw</th>
          <th>Untrained Calibrated</th>
          <th>Trained Calibrated</th>
          <th>p-value</th>
        </tr>
      </thead>
      <tbody>
        {"".join(pair_rows)}
      </tbody>
    </table>

    <h2>3. Layer-by-Layer Convergence (Depth-Calibrated T_max)</h2>
    <table>
      <thead>
        <tr>
          <th>Body Pair</th>
          <th>Best Layer Pair</th>
          <th>Raw Max</th>
          <th>Depth-Cal T_max</th>
          <th>z-score</th>
          <th>p-value</th>
        </tr>
      </thead>
      <tbody>
        {"".join(layer_rows)}
      </tbody>
    </table>

    <h2>4. Ground-Truth Purity &amp; Soft Consensus PR Pareto</h2>
    <table>
      <thead>
        <tr>
          <th>Entity / Mode</th>
          <th>Threshold &tau;</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1</th>
          <th>Directed Edges</th>
        </tr>
      </thead>
      <tbody>
        {"".join(pareto_rows)}
      </tbody>
    </table>

    <h2>5. 3-Regime Local Density (r&#772;_k) &amp; Ghost Consensus Breakdown</h2>
    <table>
      <thead>
        <tr>
          <th>Regime</th>
          <th>n_nodes</th>
          <th>True 3D k-NN Mean Dist r&#772;_k</th>
          <th>Ghost Mean Degree</th>
          <th>Mean Agreement Weight</th>
          <th>Isolated Node Ratio</th>
        </tr>
      </thead>
      <tbody>
        {"".join(regime_rows)}
      </tbody>
    </table>

    {cross_world_html}

    <h2>7. Body Registry Entries</h2>
    <table>
      <thead>
        <tr>
          <th>Entry ID</th>
          <th>Body ID</th>
          <th>Architecture</th>
          <th>Modality</th>
          <th>Weights Path</th>
          <th>Holdout Metrics</th>
        </tr>
      </thead>
      <tbody>
        {"".join(reg_rows)}
      </tbody>
    </table>

    <h2>8. Observatory Figures</h2>
    {"".join(figure_blocks)}
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


__all__ = [
    "plot_cross_world_atlas_comparison",
    "plot_layer_convergence_heatmaps",
    "plot_lorenz_attractor_ghost_map",
    "plot_lorenz_pareto_and_regime_density",
    "plot_untrained_vs_trained_alignment",
    "render_lorenz_html_report",
]
