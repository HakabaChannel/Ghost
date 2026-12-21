"""Domain-agnostic visualization engine and self-contained HTML report builder (M4, R4-4).

Forces the headless ``Agg`` backend so all plots render reliably in WSL/Linux/CI
without an X server.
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
from matplotlib.patches import Rectangle

from ghost.core.knn import chart_to_adjacency_mask
from ghost.core.types import GhostGraph, LocalChart
from ghost.eval.probes import AlignmentProbeReport, LayerConvergenceReport

_PALETTE = {
    "untrained": "#94a3b8",
    "trained_cka": "#2563eb",
    "trained_raw": "#0891b2",
    "trained_cal": "#7c3aed",
    "ghost": "#dc2626",
    "precision": "#2563eb",
    "recall": "#10b981",
    "f1": "#f59e0b",
    "noise_edge": "#cbd5e1",
    "ghost_edge_mid": "#f97316",
    "ghost_edge_full": "#b91c1c",
}

_REGIME_COLORS = (
    "#2563eb",  # blue
    "#dc2626",  # red
    "#059669",  # emerald
    "#7c3aed",  # violet
    "#d97706",  # amber
    "#0891b2",  # cyan
)


def _short_body_name(body_id: str) -> str:
    return body_id.replace("body_", "")


def _short_pair_label(pair: tuple[str, str]) -> str:
    return f"{_short_body_name(pair[0])}\nvs\n{_short_body_name(pair[1])}"


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_untrained_vs_trained_alignment(
    untrained_report: AlignmentProbeReport,
    trained_report: AlignmentProbeReport,
    output_path: str | Path,
) -> Path:
    """Plot untrained vs trained alignment across all Body pairs (Linear CKA, Raw, Calibrated)."""
    out = _ensure_parent(output_path)
    pairs = list(trained_report.pairwise_calibrations.keys())
    pair_labels = [_short_pair_label(p) for p in pairs]
    x = np.arange(len(pairs), dtype=np.float64)
    width = 0.34

    metrics_spec = [
        (
            "Platonic: Linear CKA",
            [untrained_report.pairwise_linear_cka[p] for p in pairs],
            [trained_report.pairwise_linear_cka[p] for p in pairs],
            _PALETTE["trained_cka"],
        ),
        (
            "Aristotelian: Raw kNN Jaccard",
            [untrained_report.pairwise_calibrations[p].raw_score for p in pairs],
            [trained_report.pairwise_calibrations[p].raw_score for p in pairs],
            _PALETTE["trained_raw"],
        ),
        (
            "Aristotelian: Null-Calibrated Alignment",
            [untrained_report.pairwise_calibrations[p].calibrated_score for p in pairs],
            [trained_report.pairwise_calibrations[p].calibrated_score for p in pairs],
            _PALETTE["trained_cal"],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=150)
    fig.patch.set_facecolor("white")

    for ax, (title, vals_u, vals_t, color_t) in zip(axes, metrics_spec):
        bars_u = ax.bar(
            x - width / 2.0,
            vals_u,
            width,
            label="Untrained",
            color=_PALETTE["untrained"],
            edgecolor="#475569",
            linewidth=0.7,
        )
        bars_t = ax.bar(
            x + width / 2.0,
            vals_t,
            width,
            label="Trained",
            color=color_t,
            edgecolor="#1e293b",
            linewidth=0.7,
        )
        ax.axhline(0.0, color="#64748b", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels, fontsize=8.5)
        y_min = min(-0.08, min(vals_u + vals_t) - 0.08)
        y_max = max(1.05, max(vals_u + vals_t) + 0.14)
        ax.set_ylim(y_min, y_max)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bars in (bars_u, bars_t):
            for bar in bars:
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                offset = 0.02 if h >= 0 else -0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + offset,
                    f"{h:.3f}",
                    ha="center",
                    va=va,
                    fontsize=8,
                    fontweight="bold",
                    color="#0f172a",
                )

    axes[0].set_ylabel("Alignment Score", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.5)

    u_edges = untrained_report.fingerprint.n_edges
    t_edges = trained_report.fingerprint.n_edges
    fig.suptitle(
        (
            f"Birth of the Ghost ({trained_report.world_id}) — Untrained vs Trained Alignment\n"
            f"Mean Calibrated Alignment: {untrained_report.mean_calibrated_alignment:.3f} → "
            f"{trained_report.mean_calibrated_alignment:.3f}  |  "
            f"Consensus Ghost Undirected Edges: {u_edges} → {t_edges}"
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_layer_convergence_heatmaps(
    layer_report: LayerConvergenceReport,
    output_path: str | Path,
) -> Path:
    """Plot all-layer calibrated alignment heatmaps with depth-calibrated T_max & p_value annotations."""
    out = _ensure_parent(output_path)
    pair_items = list(layer_report.pairs.items())
    n_pairs = len(pair_items)

    fig, axes = plt.subplots(1, n_pairs, figsize=(5.3 * n_pairs, 4.9), dpi=150)
    fig.patch.set_facecolor("white")
    if n_pairs == 1:
        axes = [axes]

    all_vals = np.concatenate([rep.calibrated_matrix.ravel() for _, rep in pair_items])
    vmin = float(min(0.0, np.min(all_vals)))
    vmax = float(max(0.25, np.max(all_vals)))

    im = None
    for ax, (_, rep) in zip(axes, pair_items):
        mat = rep.calibrated_matrix
        im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")

        ax.set_xticks(np.arange(len(rep.layers_b)))
        ax.set_xticklabels(rep.layers_b, fontsize=9, rotation=20, ha="right")
        ax.set_yticks(np.arange(len(rep.layers_a)))
        ax.set_yticklabels(rep.layers_a, fontsize=9)
        ax.set_xlabel(_short_body_name(rep.body_b), fontsize=10, fontweight="bold")
        ax.set_ylabel(_short_body_name(rep.body_a), fontsize=10, fontweight="bold")

        best_la, best_lb = rep.layer_max_result.best_pair
        mid = 0.5 * (vmin + vmax)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_color = "white" if val < mid else "#0f172a"
                ax.text(
                    c,
                    r,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9,
                    fontweight="bold" if (r, c) == (best_la, best_lb) else "normal",
                )

        # Highlight depth-calibrated best layer pair.
        rect = Rectangle(
            (best_lb - 0.5, best_la - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="#ef4444",
            linewidth=2.4,
        )
        ax.add_patch(rect)

        lm = rep.layer_max_result
        ax.set_title(
            (
                f"{_short_body_name(rep.body_a)} vs {_short_body_name(rep.body_b)}\n"
                f"Best: ({rep.best_layer_pair[0]}, {rep.best_layer_pair[1]})\n"
                f"Depth-Cal T_max={lm.calibrated_score:.3f} (p={lm.p_value:.4f})"
            ),
            fontsize=10,
            fontweight="bold",
            pad=8,
        )

    fig.suptitle(
        f"Layer-by-Layer Aristotelian Convergence Heatmaps (k={layer_report.k}, metric={layer_report.metric})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.93, 0.91))
    if im is not None:
        cbar_ax = fig.add_axes([0.945, 0.16, 0.016, 0.68])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Calibrated Alignment Score", fontsize=9.5)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_phase_space_ghost_map(
    coords_2d: np.ndarray,
    regimes: Sequence[str],
    ghost: GhostGraph | None,
    body_charts: Mapping[str, LocalChart],
    output_path: str | Path,
    *,
    axis_labels: tuple[str, str] = ("dim_0", "dim_1"),
    title: str = "Phase Space Ghost Topology Map",
    wrap_x_threshold: float | None = None,
) -> Path:
    """Plot 2D manifold points colored by regime with consensus Ghost skeleton vs single-body noise edges."""
    out = _ensure_parent(output_path)
    pts = np.asarray(coords_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"coords_2d must have shape (N, 2), got {pts.shape}.")
    n_nodes = pts.shape[0]
    regime_arr = np.asarray([str(r) for r in regimes])
    if regime_arr.shape[0] != n_nodes:
        raise ValueError(
            f"len(regimes) ({regime_arr.shape[0]}) must match coords_2d rows ({n_nodes})."
        )

    # Collect undirected consensus Ghost edges and weights.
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

    # Collect single-body-only (non-consensus) edges.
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

    def _split_segments(edge_keys: Sequence[tuple[int, int]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        direct: list[np.ndarray] = []
        wrapped: list[np.ndarray] = []
        for u, v in edge_keys:
            seg = np.array([pts[u], pts[v]], dtype=np.float64)
            if wrap_x_threshold is not None and abs(pts[u, 0] - pts[v, 0]) > wrap_x_threshold:
                wrapped.append(seg)
            else:
                direct.append(seg)
        return direct, wrapped

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=150)
    fig.patch.set_facecolor("white")

    # 1. Single-body noise edges (thin, faint background).
    noise_direct, _ = _split_segments(sorted(noise_edges))
    if noise_direct:
        lc_noise = LineCollection(
            noise_direct,
            colors=_PALETTE["noise_edge"],
            linewidths=0.45,
            alpha=0.28,
            zorder=1,
            label=f"Single-body only edges ({len(noise_edges)})",
        )
        ax.add_collection(lc_noise)

    # 2. Consensus Ghost skeleton edges (bold foreground).
    mid_keys = [k for k, w in ghost_edges.items() if w < 0.99]
    full_keys = [k for k, w in ghost_edges.items() if w >= 0.99]

    mid_direct, mid_wrapped = _split_segments(mid_keys)
    full_direct, full_wrapped = _split_segments(full_keys)

    if mid_direct:
        ax.add_collection(
            LineCollection(
                mid_direct,
                colors=_PALETTE["ghost_edge_mid"],
                linewidths=1.45,
                alpha=0.72,
                zorder=2,
                label=f"Ghost consensus edges (<100%, n={len(mid_keys)})",
            )
        )
    if mid_wrapped:
        ax.add_collection(
            LineCollection(
                mid_wrapped,
                colors=_PALETTE["ghost_edge_mid"],
                linewidths=0.8,
                linestyles=":",
                alpha=0.22,
                zorder=2,
            )
        )
    if full_direct:
        ax.add_collection(
            LineCollection(
                full_direct,
                colors=_PALETTE["ghost_edge_full"],
                linewidths=2.1,
                alpha=0.88,
                zorder=3,
                label=f"Ghost unanimous edges (100%, n={len(full_keys)})",
            )
        )
    if full_wrapped:
        ax.add_collection(
            LineCollection(
                full_wrapped,
                colors=_PALETTE["ghost_edge_full"],
                linewidths=1.0,
                linestyles=":",
                alpha=0.28,
                zorder=3,
            )
        )

    # 3. Anchor nodes colored by regime.
    unique_regimes = sorted(set(regime_arr.tolist()))
    for idx, label in enumerate(unique_regimes):
        mask = regime_arr == label
        color = _REGIME_COLORS[idx % len(_REGIME_COLORS)]
        ax.scatter(
            pts[mask, 0],
            pts[mask, 1],
            s=36,
            c=color,
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
            label=f"Regime: {label} (n={int(np.count_nonzero(mask))})",
        )

    ax.set_xlabel(axis_labels[0], fontsize=10.5, fontweight="bold")
    ax.set_ylabel(axis_labels[1], fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"{title}\nConsensus Ghost Undirected Edges: {len(ghost_edges)}  |  Single-Body-Only Edges Filtered: {len(noise_edges)}",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_purity_and_regime_breakdown(
    trained_report: AlignmentProbeReport,
    regime_breakdown: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
) -> Path:
    """Plot GT Precision/Recall/F1 (Single Bodies vs Consensus Ghost) and per-regime agreement stats."""
    out = _ensure_parent(output_path)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=150)
    fig.patch.set_facecolor("white")

    # Left panel: Single Bodies vs Consensus Ghost against Ground Truth.
    entities = [_short_body_name(bid) for bid in trained_report.body_ids] + [
        "Consensus\nGhost"
    ]
    precisions = [
        trained_report.body_gt_metrics[bid]["precision"]
        for bid in trained_report.body_ids
    ] + [trained_report.ghost_gt_metrics["precision"]]
    recalls = [
        trained_report.body_gt_metrics[bid]["recall"]
        for bid in trained_report.body_ids
    ] + [trained_report.ghost_gt_metrics["recall"]]
    f1s = [
        trained_report.body_gt_metrics[bid]["f1"] for bid in trained_report.body_ids
    ] + [trained_report.ghost_gt_metrics["f1"]]

    x = np.arange(len(entities), dtype=np.float64)
    w = 0.25
    b_p = ax_left.bar(
        x - w, precisions, w, label="Precision", color=_PALETTE["precision"]
    )
    b_r = ax_left.bar(x, recalls, w, label="Recall", color=_PALETTE["recall"])
    b_f = ax_left.bar(x + w, f1s, w, label="F1", color=_PALETTE["f1"])

    for bars in (b_p, b_r, b_f):
        for bar in bars:
            h = bar.get_height()
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax_left.set_title(
        "Ground-Truth Neighborhood Purity:\nSingle Bodies vs Consensus Ghost",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(entities, fontsize=9)
    ax_left.set_ylim(0.0, 1.12)
    ax_left.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax_left.grid(axis="y", linestyle=":", alpha=0.5)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Right panel: Regime breakdown (mean degree on left axis, agreement weight & isolated ratio on right axis).
    regimes = sorted(regime_breakdown.keys())
    xr = np.arange(len(regimes), dtype=np.float64)
    mean_degs = [float(regime_breakdown[r]["mean_degree"]) for r in regimes]
    mean_weights = [
        float(regime_breakdown[r]["mean_agreement_weight"]) for r in regimes
    ]
    iso_ratios = [float(regime_breakdown[r]["isolated_node_ratio"]) for r in regimes]

    w2 = 0.34
    bars_deg = ax_right.bar(
        xr - w2 / 2.0,
        mean_degs,
        w2,
        label="Mean Ghost Degree",
        color="#3b82f6",
        alpha=0.88,
    )
    ax_right.set_ylabel("Mean Incident Ghost Edges / Node", fontsize=9.5, fontweight="bold", color="#1d4ed8")
    ax_right.tick_params(axis="y", labelcolor="#1d4ed8")
    ax_right.set_ylim(0.0, max(mean_degs + [1.0]) * 1.28)
    ax_right.set_xticks(xr)
    ax_right.set_xticklabels(
        [f"{r}\n(n={int(regime_breakdown[r]['n_nodes'])})" for r in regimes],
        fontsize=9,
    )
    ax_right.grid(axis="y", linestyle=":", alpha=0.45)
    ax_right.spines["top"].set_visible(False)

    for bar in bars_deg:
        h = bar.get_height()
        ax_right.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.08,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#1e3a8a",
        )

    ax_right2 = ax_right.twinx()
    bars_w = ax_right2.bar(
        xr + w2 / 2.0,
        mean_weights,
        w2,
        label="Mean Agreement Weight",
        color="#10b981",
        alpha=0.85,
    )
    line_iso = ax_right2.plot(
        xr,
        iso_ratios,
        color="#dc2626",
        marker="o",
        linewidth=2.0,
        markersize=6,
        label="Isolated Node Ratio",
    )
    ax_right2.set_ylabel("Agreement Weight / Isolated Ratio", fontsize=9.5, fontweight="bold", color="#065f46")
    ax_right2.set_ylim(0.0, 1.18)
    ax_right2.spines["top"].set_visible(False)

    for bar in bars_w:
        h = bar.get_height()
        ax_right2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.02,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#065f46",
        )

    h1, l1 = ax_right.get_legend_handles_labels()
    h2, l2 = ax_right2.get_legend_handles_labels()
    ax_right.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=True)
    ax_right.set_title(
        "Regime-Wise Ghost Consensus Breakdown",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(
        f"Ghost Purity Enhancement & Regime Topology ({trained_report.world_id})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _encode_png_base64(path: Path) -> str:
    data = path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def _fmt(val: Any, digits: int = 4) -> str:
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return html.escape(str(val))


def render_html_report(
    summary: dict[str, Any],
    figure_paths: dict[str, Path],
    output_path: Path,
) -> Path:
    """Render a self-contained HTML observatory report with Base64-embedded PNG figures."""
    out = _ensure_parent(output_path)

    untrained = summary.get("untrained_probe", {})
    trained = summary.get("trained_probe", {})
    layer_conv = summary.get("layer_convergence", {})
    holdout = summary.get("holdout_metrics", {})
    regimes = summary.get("regime_breakdown", {})
    fingerprint = trained.get("fingerprint", {})
    registry_entries = summary.get("body_registry_entries", [])

    # Build Untrained vs Trained pair rows.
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

    # Build Layer Convergence rows.
    layer_rows: list[str] = []
    for pair_key, linfo in layer_conv.get("pairs", {}).items():
        pair_label = html.escape(pair_key.replace("__vs__", " vs "))
        best_layers = linfo.get("best_layer_pair", ["?", "?"])
        layer_rows.append(
            "<tr>"
            f"<td>{pair_label}</td>"
            f"<td><code>{html.escape(str(best_layers[0]))} &harr; {html.escape(str(best_layers[1]))}</code></td>"
            f"<td>{_fmt(linfo.get('raw_max', 0.0))}</td>"
            f"<td><strong>{_fmt(linfo.get('calibrated_t_max', 0.0))}</strong></td>"
            f"<td>{_fmt(linfo.get('z_score', 0.0), 2)}</td>"
            f"<td>{_fmt(linfo.get('p_value', 1.0))}</td>"
            "</tr>"
        )

    # Build Holdout + GT purity rows.
    purity_rows: list[str] = []
    for bid, gtm in trained.get("body_gt_metrics", {}).items():
        hm = holdout.get(bid, {})
        purity_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{_fmt(hm.get('mse', 0.0), 5)}</td>"
            f"<td>{_fmt(hm.get('r2', 0.0), 4)}</td>"
            f"<td>{_fmt(gtm.get('precision', 0.0))}</td>"
            f"<td>{_fmt(gtm.get('recall', 0.0))}</td>"
            f"<td>{_fmt(gtm.get('f1', 0.0))}</td>"
            f"<td>{_fmt(gtm.get('n_edges', 0))}</td>"
            "</tr>"
        )
    ghost_gt = trained.get("ghost_gt_metrics", {})
    purity_rows.append(
        "<tr class='highlight-row'>"
        "<td><strong>Consensus Ghost</strong></td>"
        "<td>&mdash;</td><td>&mdash;</td>"
        f"<td><strong>{_fmt(ghost_gt.get('precision', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('recall', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('f1', 0.0))}</strong></td>"
        f"<td><strong>{_fmt(ghost_gt.get('n_edges', 0))}</strong></td>"
        "</tr>"
    )

    # Build Regime Breakdown rows.
    regime_rows: list[str] = []
    for r_label, stats in sorted(regimes.items()):
        regime_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(r_label)}</strong></td>"
            f"<td>{_fmt(stats.get('n_nodes', 0))}</td>"
            f"<td>{_fmt(stats.get('total_incident_edges', 0))}</td>"
            f"<td>{_fmt(stats.get('mean_degree', 0.0), 3)}</td>"
            f"<td>{_fmt(stats.get('mean_agreement_weight', 0.0), 3)}</td>"
            f"<td>{_fmt(stats.get('isolated_node_ratio', 0.0), 3)}</td>"
            "</tr>"
        )

    # Build GhostFingerprint rows.
    fp_rows: list[str] = []
    for key, val in fingerprint.items():
        if key == "laplacian_spectrum":
            spec_str = ", ".join(f"{float(v):.4f}" for v in val)
            fp_rows.append(f"<tr><td><code>{html.escape(key)}</code></td><td><code>[{spec_str}]</code></td></tr>")
        else:
            fp_rows.append(f"<tr><td><code>{html.escape(key)}</code></td><td>{_fmt(val)}</td></tr>")

    # Build BodyRegistryEntry rows.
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

    # Embed all figures as Base64 PNG data URIs.
    figure_blocks: list[str] = []
    for fig_key, fig_path in figure_paths.items():
        p = Path(fig_path)
        b64 = _encode_png_base64(p)
        caption = html.escape(fig_key.replace("_", " ").title())
        figure_blocks.append(
            "<div class='figure-card'>"
            f"<h3>{caption}</h3>"
            f"<img src='data:image/png;base64,{b64}' alt='{caption}' />"
            "</div>"
        )

    world_id = html.escape(str(summary.get("world_id", "unknown_world")))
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
      max-width: 1180px;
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
      border-left: 4px solid #2563eb;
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
    .highlight-row {{ background: #eff6ff; }}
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
    <h1>Project Ghost Observatory Report</h1>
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

    <h2>1. Untrained vs Trained Alignment (Platonic CKA vs Aristotelian Null-Calibrated)</h2>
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
          <th>Trained p-value</th>
        </tr>
      </thead>
      <tbody>{''.join(pair_rows)}</tbody>
    </table>

    <h2>2. Layer-by-Layer Convergence (Depth-Calibrated T_max)</h2>
    <table>
      <thead>
        <tr>
          <th>Body Pair</th>
          <th>Best Layer Pair</th>
          <th>Raw Max</th>
          <th>Depth-Calibrated T_max</th>
          <th>z-score</th>
          <th>p-value</th>
        </tr>
      </thead>
      <tbody>{''.join(layer_rows)}</tbody>
    </table>

    <h2>3. Holdout Prediction &amp; Ground-Truth Neighborhood Purity</h2>
    <table>
      <thead>
        <tr>
          <th>Entity</th>
          <th>Holdout MSE</th>
          <th>Holdout R&sup2;</th>
          <th>GT Precision</th>
          <th>GT Recall</th>
          <th>GT F1</th>
          <th>Directed Edges</th>
        </tr>
      </thead>
      <tbody>{''.join(purity_rows)}</tbody>
    </table>

    <h2>4. Regime-Wise Consensus Breakdown</h2>
    <table>
      <thead>
        <tr>
          <th>Regime</th>
          <th>Nodes</th>
          <th>Total Incident Edges</th>
          <th>Mean Degree</th>
          <th>Mean Agreement Weight</th>
          <th>Isolated Node Ratio</th>
        </tr>
      </thead>
      <tbody>{''.join(regime_rows)}</tbody>
    </table>

    <h2>5. Ghost Structural Fingerprint</h2>
    <table>
      <thead><tr><th>Feature</th><th>Value</th></tr></thead>
      <tbody>{''.join(fp_rows)}</tbody>
    </table>

    <h2>6. Body Registry Entries</h2>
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
      <tbody>{''.join(reg_rows)}</tbody>
    </table>

    <h2>7. Observatory Visual Plates</h2>
    {''.join(figure_blocks)}
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
