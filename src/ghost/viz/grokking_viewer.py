"""Phase 4 Modular Arithmetic Grokking & 3-World Atlas visualization engine (M8B, R8B-2).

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

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from ghost.core.types import GhostGraph

_ROLE_LABELS: dict[str, str] = {
    "transformer": "Transformer (tokens)",
    "onehot": "One-Hot MLP (onehot)",
    "binary": "Binary MLP (binary)",
}
_ROLE_SHORT: dict[str, str] = {
    "transformer": "Trans",
    "onehot": "OneHot",
    "binary": "Binary",
}
_ROLE_COLORS: dict[str, str] = {
    "transformer": "#2563eb",
    "onehot": "#059669",
    "binary": "#d97706",
}
_PAIR_COLORS: tuple[str, ...] = ("#2563eb", "#059669", "#d97706", "#7c3aed")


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


def _short_body_label(body_id: str) -> str:
    low = body_id.lower()
    if "transformer" in low:
        return "Trans"
    if "onehot" in low:
        return "OneHot"
    if "binary" in low:
        return "Binary"
    return body_id


def plot_grokking_phase_transition_dynamics(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Phase 4 Grokking Dynamics: 3-View Consensus Ghost Emergence (wd>0 vs wd=0)",
) -> Path:
    """Plot 3-panel vertical phase transition dynamics over training steps.

    Top: Train acc (faint) and Val acc (solid=wd>0, dashed=wd=0) for 3 Bodies.
    Middle: 3-view Consensus Ghost calibrated alignment (thick) + 3 pairwise alignments.
    Bottom: Per-Body S^1 gt_cal (left axis) and Fourier top5_energy_ratio (right axis).
    """
    out = _ensure_parent(output_path)

    traj = summary.get("trajectories", {})
    grok_ckpts = list(traj.get("grokking", []))
    mem_ckpts = list(traj.get("memorization", []))

    roles = ("transformer", "onehot", "binary")
    steps_g = [int(c["step"]) for c in grok_ckpts]
    steps_m = [int(c["step"]) for c in mem_ckpts]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.6, 13.8), sharex=True, dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel 1: Train Acc & Val Acc ----
    for role in roles:
        col = _ROLE_COLORS[role]
        lbl = _ROLE_LABELS[role]
        if grok_ckpts:
            tr_g = [float(c["bodies"][role]["train_acc"]) for c in grok_ckpts]
            va_g = [float(c["bodies"][role]["val_acc"]) for c in grok_ckpts]
            ax1.plot(steps_g, tr_g, color=col, linestyle=":", linewidth=1.2, alpha=0.40)
            ax1.plot(
                steps_g,
                va_g,
                color=col,
                linestyle="-",
                linewidth=2.3,
                marker="o",
                markersize=3.8,
                label=f"{lbl} Val (wd>0)",
            )
        if mem_ckpts:
            va_m = [float(c["bodies"][role]["val_acc"]) for c in mem_ckpts]
            ax1.plot(
                steps_m,
                va_m,
                color=col,
                linestyle="--",
                linewidth=1.7,
                alpha=0.78,
                label=f"{lbl} Val (wd=0)",
            )

    ax1.plot([], [], color="#475569", linestyle=":", linewidth=1.3, alpha=0.65, label="Train Acc (wd>0, faint)")
    ax1.set_ylabel("Classification Accuracy", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-0.03, 1.07)
    ax1.set_title(
        "1. Generalization (Val Acc) vs Memorization (Train Acc): Grokking (wd>0) vs Null (wd=0)",
        fontsize=11.5,
        fontweight="bold",
        pad=6,
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center right", fontsize=8.0, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel 2: 3-View Consensus Ghost & Pairwise Calibrated Alignment ----
    if grok_ckpts:
        mean_g = [float(c["mean_calibrated_alignment"]) for c in grok_ckpts]
        ax2.plot(
            steps_g,
            mean_g,
            color="#0f172a",
            linestyle="-",
            linewidth=3.0,
            marker="s",
            markersize=4.5,
            zorder=5,
            label="3-View Consensus Ghost Mean (wd>0)",
        )
        pair_keys_g = list(grok_ckpts[0].get("pairwise_calibrated_alignment", {}).keys())
        for idx, pk in enumerate(pair_keys_g):
            vals = [float(c["pairwise_calibrated_alignment"].get(pk, 0.0)) for c in grok_ckpts]
            p_lbl = pk.replace("__vs__", " vs ")
            ax2.plot(
                steps_g,
                vals,
                color=_PAIR_COLORS[idx % len(_PAIR_COLORS)],
                linestyle="-",
                linewidth=1.5,
                alpha=0.82,
                label=f"{p_lbl} (wd>0)",
            )

    if mem_ckpts:
        mean_m = [float(c["mean_calibrated_alignment"]) for c in mem_ckpts]
        ax2.plot(
            steps_m,
            mean_m,
            color="#64748b",
            linestyle="--",
            linewidth=2.4,
            zorder=4,
            label="3-View Consensus Ghost Mean (wd=0)",
        )
        pair_keys_m = list(mem_ckpts[0].get("pairwise_calibrated_alignment", {}).keys())
        for idx, pk in enumerate(pair_keys_m):
            vals = [float(c["pairwise_calibrated_alignment"].get(pk, 0.0)) for c in mem_ckpts]
            p_lbl = pk.replace("__vs__", " vs ")
            ax2.plot(
                steps_m,
                vals,
                color=_PAIR_COLORS[idx % len(_PAIR_COLORS)],
                linestyle="--",
                linewidth=1.2,
                alpha=0.58,
                label=f"{p_lbl} (wd=0)",
            )

    ax2.axhline(0.0, color="#94a3b8", linewidth=0.9, linestyle="-")
    ax2.set_ylabel("Calibrated Alignment Score", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(-0.08, 1.05)
    ax2.set_title(
        "2. 3-View Consensus Ghost Calibrated Alignment & Pairwise Agreement",
        fontsize=11.5,
        fontweight="bold",
        pad=6,
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel 3: S^1 gt_cal (left) & Fourier Top-5 Energy Ratio (right) ----
    ax3_r = ax3.twinx()
    for role in roles:
        col = _ROLE_COLORS[role]
        short = _ROLE_SHORT[role]
        if grok_ckpts:
            gt_g = [float(c["bodies"][role]["gt_s1_cal"]) for c in grok_ckpts]
            f5_g = [float(c["bodies"][role]["fourier"]["top5_energy_ratio"]) for c in grok_ckpts]
            ax3.plot(
                steps_g,
                gt_g,
                color=col,
                linestyle="-",
                linewidth=2.2,
                marker="o",
                markersize=3.6,
                label=f"{short} S1 gt_cal (wd>0)",
            )
            ax3_r.plot(
                steps_g,
                f5_g,
                color=col,
                linestyle="-.",
                linewidth=1.8,
                marker="^",
                markersize=3.8,
                alpha=0.85,
                label=f"{short} Fourier Top-5 (wd>0)",
            )
        if mem_ckpts:
            gt_m = [float(c["bodies"][role]["gt_s1_cal"]) for c in mem_ckpts]
            f5_m = [float(c["bodies"][role]["fourier"]["top5_energy_ratio"]) for c in mem_ckpts]
            ax3.plot(
                steps_m,
                gt_m,
                color=col,
                linestyle="--",
                linewidth=1.4,
                alpha=0.55,
                label=f"{short} S1 gt_cal (wd=0)",
            )
            ax3_r.plot(
                steps_m,
                f5_m,
                color=col,
                linestyle=":",
                linewidth=1.4,
                alpha=0.55,
                label=f"{short} Fourier Top-5 (wd=0)",
            )

    ax3.set_xlabel("Optimization Step", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Target Circle $S^1$ Calibrated Alignment", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax3_r.set_ylabel("Fourier Top-5 Energy Ratio", fontsize=10.0, fontweight="bold", color="#334155")
    ax3.set_ylim(-0.08, 1.07)
    ax3_r.set_ylim(-0.08, 1.07)
    ax3.set_title(
        "3. Geometry & Spectral Emergence: Target Circle $S^1$ gt_cal vs Fourier Top-5 Concentration",
        fontsize=11.5,
        fontweight="bold",
        pad=6,
    )
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=7.3,
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_layer_s1_vs_t2_and_convergence(
    layer_gt_metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
    layer_convergence: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Final Step (wd>0): Layer-wise T^2 -> S^1 Transition & All-Layer Convergence",
) -> Path:
    """Plot left grouped bars (S^1 vs T^2 gt_cal per layer) and right 3-pair convergence heatmaps."""
    out = _ensure_parent(output_path)

    fig = plt.figure(figsize=(16.5, 6.8), dpi=150)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.35], wspace=0.22)

    # ---- Left panel: Per-Body x Layer S^1 vs T^2 gt_cal ----
    ax_bar = fig.add_subplot(outer[0, 0])
    labels: list[str] = []
    s1_vals: list[float] = []
    t2_vals: list[float] = []
    group_boundaries: list[float] = []

    role_order = [r for r in ("transformer", "onehot", "binary") if r in layer_gt_metrics]
    for extra in layer_gt_metrics:
        if extra not in role_order:
            role_order.append(extra)

    cursor = 0
    for r_idx, role in enumerate(role_order):
        if r_idx > 0:
            group_boundaries.append(cursor - 0.5)
        lmap = layer_gt_metrics[role]
        short = _ROLE_SHORT.get(role, role)
        for lname, lstats in lmap.items():
            labels.append(f"{short}\n{lname}")
            s1_vals.append(float(lstats.get("gt_s1_cal", 0.0)))
            t2_vals.append(float(lstats.get("gt_t2_cal", 0.0)))
            cursor += 1

    x = np.arange(len(labels), dtype=np.float64)
    width = 0.38
    bars_t2 = ax_bar.bar(
        x - width / 2.0,
        t2_vals,
        width,
        label=r"Input Torus $T^2$ gt_cal",
        color="#94a3b8",
        edgecolor="#1e293b",
        linewidth=0.7,
    )
    bars_s1 = ax_bar.bar(
        x + width / 2.0,
        s1_vals,
        width,
        label=r"Target Circle $S^1$ gt_cal",
        color="#2563eb",
        edgecolor="#1e293b",
        linewidth=0.7,
    )

    for b in list(bars_t2) + list(bars_s1):
        h = b.get_height()
        y_txt = h + 0.015 if h >= 0 else h - 0.045
        ax_bar.text(
            b.get_x() + b.get_width() / 2.0,
            y_txt,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0f172a",
        )

    for xb in group_boundaries:
        ax_bar.axvline(xb, color="#cbd5e1", linestyle="--", linewidth=1.2)

    ax_bar.axhline(0.0, color="#64748b", linewidth=0.9)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=8.0)
    y_min = min([-0.05] + s1_vals + t2_vals) - 0.05
    y_max = max([0.4] + s1_vals + t2_vals) + 0.14
    ax_bar.set_ylim(max(-0.2, y_min), min(1.15, y_max))
    ax_bar.set_ylabel("Permutation-Null Calibrated Alignment", fontsize=10.0, fontweight="bold")
    ax_bar.set_title(
        r"Layer-wise Geometry: Shallow $T^2$ vs Deep $S^1$ Transition",
        fontsize=11.2,
        fontweight="bold",
        pad=8,
    )
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor="white")

    # ---- Right panel: 3-Pair All-Layer Convergence Heatmaps ----
    pairs_dict = layer_convergence.get("pairs", {})
    pair_items = list(pairs_dict.items())
    n_pairs = max(1, len(pair_items))
    inner = gridspec.GridSpecFromSubplotSpec(1, n_pairs, subplot_spec=outer[0, 1], wspace=0.38)

    all_vals: list[float] = []
    for _, pinfo in pair_items:
        mat = np.asarray(pinfo.get("calibrated_matrix", [[0.0]]), dtype=np.float64)
        all_vals.extend(mat.ravel().tolist())
    vmax = max(0.25, max(all_vals) if all_vals else 0.5)
    vmin = min(0.0, min(all_vals) if all_vals else 0.0)

    for idx, (pair_key, pinfo) in enumerate(pair_items):
        ax_h = fig.add_subplot(inner[0, idx])
        mat = np.asarray(pinfo.get("calibrated_matrix", [[0.0]]), dtype=np.float64)
        layers_a = [str(x) for x in pinfo.get("layers_a", [])]
        layers_b = [str(x) for x in pinfo.get("layers_b", [])]
        body_a = _short_body_label(str(pinfo.get("body_a", pair_key.split("__vs__")[0])))
        body_b = _short_body_label(str(pinfo.get("body_b", pair_key.split("__vs__")[-1])))

        im = ax_h.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax_h.set_xticks(np.arange(len(layers_b)))
        ax_h.set_xticklabels(layers_b, rotation=32, ha="right", fontsize=8.0)
        ax_h.set_yticks(np.arange(len(layers_a)))
        ax_h.set_yticklabels(layers_a, fontsize=8.0)
        ax_h.set_xlabel(body_b, fontsize=9.0, fontweight="bold")
        ax_h.set_ylabel(body_a, fontsize=9.0, fontweight="bold")

        best_idx = pinfo.get("best_pair_indices", [-1, -1])
        mid_val = 0.5 * (vmin + vmax)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = float(mat[r, c])
                is_best = (r == int(best_idx[0]) and c == int(best_idx[1]))
                txt_col = "white" if val < mid_val else "#0f172a"
                ax_h.text(
                    c,
                    r,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold" if is_best else "normal",
                    color=txt_col,
                )
                if is_best:
                    rect = plt.Rectangle(
                        (c - 0.48, r - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#f97316",
                        linewidth=2.0,
                    )
                    ax_h.add_patch(rect)

        t_max = float(pinfo.get("calibrated_t_max", 0.0))
        p_val = float(pinfo.get("p_value", 1.0))
        bp = pinfo.get("best_layer_pair", ["?", "?"])
        ax_h.set_title(
            f"{body_a} vs {body_b}\n$T_{{max}}$={t_max:.3f} (p={p_val:.4f})\nbest: {bp[0]}/{bp[1]}",
            fontsize=8.8,
            fontweight="bold",
            pad=6,
        )
        if idx == n_pairs - 1:
            cbar = fig.colorbar(im, ax=ax_h, fraction=0.065, pad=0.06)
            cbar.ax.tick_params(labelsize=7.5)

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.055, right=0.965, top=0.84, bottom=0.14)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _compute_circle_coords(targets: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Place anchors on unit circle by residue class c with deterministic radial jitter."""
    n = int(targets.shape[0])
    angles = 2.0 * np.pi * targets.astype(np.float64) / float(p)
    radii = np.ones(n, dtype=np.float64)

    class_to_indices: dict[int, list[int]] = {}
    for idx, c in enumerate(targets.tolist()):
        class_to_indices.setdefault(int(c), []).append(idx)

    for idxs in class_to_indices.values():
        m = len(idxs)
        if m == 1:
            radii[idxs[0]] = 1.0
        else:
            offsets = np.linspace(-0.14, 0.14, m, dtype=np.float64)
            for local_i, node_i in enumerate(idxs):
                radii[node_i] = 1.0 + float(offsets[local_i])

    x = radii * np.cos(angles)
    y = radii * np.sin(angles)
    return x, y


def _draw_circle_ghost_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    targets: np.ndarray,
    p: int,
    ghost: GhostGraph | None,
    panel_title: str,
) -> None:
    # Draw reference unit circle guide
    theta_ref = np.linspace(0.0, 2.0 * np.pi, 360)
    ax.plot(np.cos(theta_ref), np.sin(theta_ref), color="#e2e8f0", linewidth=1.2, linestyle="--", zorder=1)

    n_undir = 0
    if ghost is not None and ghost.n_edges > 0:
        undir: dict[tuple[int, int], list[float]] = {}
        for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
            u, v = int(u_raw), int(v_raw)
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            undir.setdefault(key, []).append(float(w_raw))

        segs_weak: list[list[tuple[float, float]]] = []
        segs_strong: list[list[tuple[float, float]]] = []
        for (u, v), ws in undir.items():
            w = float(np.mean(ws))
            seg = [(float(x[u]), float(y[u])), (float(x[v]), float(y[v]))]
            if w >= 0.95:
                segs_strong.append(seg)
            else:
                segs_weak.append(seg)
        n_undir = len(undir)

        if segs_weak:
            lc_w = LineCollection(segs_weak, colors="#64748b", linewidths=0.55, alpha=0.22, zorder=2)
            ax.add_collection(lc_w)
        if segs_strong:
            lc_s = LineCollection(segs_strong, colors="#0f172a", linewidths=1.15, alpha=0.55, zorder=3)
            ax.add_collection(lc_s)
    else:
        ax.text(
            0.0,
            0.0,
            "No consensus edges\n(ghost = None)",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#64748b",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    sc = ax.scatter(
        x,
        y,
        c=targets.astype(np.float64) / float(p),
        cmap="hsv",
        s=26,
        edgecolors="#0f172a",
        linewidths=0.35,
        zorder=4,
    )
    _ = sc

    # Annotate cardinal residue classes (0, p/4, p/2, 3p/4)
    for c_mark in (0, p // 4, p // 2, (3 * p) // 4):
        ang = 2.0 * np.pi * c_mark / float(p)
        ax.text(
            1.25 * np.cos(ang),
            1.25 * np.sin(ang),
            f"c={c_mark}",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#334155",
        )

    cal_txt = f"{ghost.calibrated_alignment_score:.3f}" if ghost is not None else "0.000"
    ax.set_title(
        f"{panel_title}\nundirected edges={n_undir} | cal_align={cal_txt}",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def plot_s1_circle_ghost_topology(
    eval_targets: np.ndarray,
    p: int,
    mem_ghost: GhostGraph | None,
    grok_ghost: GhostGraph | None,
    output_path: str | Path,
    *,
    title: str = "S^1 Residue Circle Ghost Topology: Non-Grokking (wd=0) vs Grokking (wd>0)",
) -> Path:
    """Plot eval anchors on the S^1 residue circle with 3-view Consensus Ghost edges."""
    out = _ensure_parent(output_path)
    targets_arr = np.asarray(eval_targets, dtype=np.int64)
    x, y = _compute_circle_coords(targets_arr, int(p))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 6.8), dpi=150)
    fig.patch.set_facecolor("white")

    _draw_circle_ghost_panel(
        ax_l,
        x,
        y,
        targets_arr,
        int(p),
        mem_ghost,
        "Non-Grokking Control (wd = 0.0)",
    )
    _draw_circle_ghost_panel(
        ax_r,
        x,
        y,
        targets_arr,
        int(p),
        grok_ghost,
        "Grokking Complete (wd > 0)",
    )

    # Legend strip at bottom
    fig.legend(
        handles=[
            plt.Line2D([0], [0], color="#0f172a", lw=1.8, alpha=0.75, label="3/3 Unanimous Edge (w = 1.0)"),
            plt.Line2D([0], [0], color="#64748b", lw=1.0, alpha=0.45, label="2/3 Majority Edge (w = 0.67)"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=9.0,
        frameon=True,
        facecolor="white",
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_wd_vs_null_and_rewired_control(
    four_condition_control: Mapping[str, Mapping[str, Any]],
    final_body_comparison: Mapping[str, Mapping[str, Mapping[str, Any]]],
    output_path: str | Path,
    *,
    title: str = "Two-Tier Null Control: Rewired Topology Collapse & Per-Body wd>0 vs wd=0 Diagnosis",
) -> Path:
    """Plot 4-condition topology control (left) and per-Body wd>0 vs wd=0 breakdown (right)."""
    out = _ensure_parent(output_path)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left panel: 4-Condition Control ----
    cond_order = [
        ("grokking", "Grokking\n(wd > 0)"),
        ("memorization", "Non-Grokking\n(wd = 0)"),
        ("rewired_er", "Rewired Null\n(ER)"),
        ("rewired_deg", "Rewired Null\n(Deg-Pres)"),
    ]
    cond_labels = [lbl for _, lbl in cond_order]
    cc_vals = [float(four_condition_control.get(k, {}).get("fingerprint", {}).get("mean_clustering_coeff", 0.0)) for k, _ in cond_order]
    s1_cal_vals = [float(four_condition_control.get(k, {}).get("gt_s1_calibrated_alignment", 0.0)) for k, _ in cond_order]
    s1_f1_vals = [float(four_condition_control.get(k, {}).get("gt_s1_metrics", {}).get("f1", 0.0)) for k, _ in cond_order]

    xc = np.arange(len(cond_order), dtype=np.float64)
    w = 0.25
    b1 = ax_l.bar(xc - w, cc_vals, w, label="Clustering Coeff", color="#2563eb", edgecolor="#1e293b", linewidth=0.7)
    b2 = ax_l.bar(xc, s1_cal_vals, w, label=r"$S^1$ Calibrated Align", color="#059669", edgecolor="#1e293b", linewidth=0.7)
    b3 = ax_l.bar(xc + w, s1_f1_vals, w, label=r"$S^1$ GT F1", color="#d97706", edgecolor="#1e293b", linewidth=0.7)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax_l.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 0.0) + 0.015,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
        )

    ax_l.axhline(0.0, color="#64748b", linewidth=0.9)
    ax_l.set_xticks(xc)
    ax_l.set_xticklabels(cond_labels, fontsize=9.0, fontweight="bold")
    ax_l.set_ylim(-0.08, 1.15)
    ax_l.set_ylabel("Score / Ratio", fontsize=10.0, fontweight="bold")
    ax_l.set_title("4-Condition Ghost Topology & $S^1$ Control", fontsize=11.3, fontweight="bold", pad=8)
    ax_l.grid(axis="y", linestyle=":", alpha=0.5)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")

    # ---- Right panel: Per-Body wd>0 vs wd=0 (val_acc, S^1 gt_cal, Fourier Top-5) ----
    roles = ("transformer", "onehot", "binary")
    grok_bodies = final_body_comparison.get("grokking", {})
    mem_bodies = final_body_comparison.get("memorization", {})

    x_labels: list[str] = []
    val_accs: list[float] = []
    s1_cals: list[float] = []
    f5_vals: list[float] = []
    for role in roles:
        short = _ROLE_SHORT[role]
        for cond_tag, bmap in (("wd>0", grok_bodies), ("wd=0", mem_bodies)):
            info = bmap.get(role, {})
            x_labels.append(f"{short}\n({cond_tag})")
            val_accs.append(float(info.get("val_acc", 0.0)))
            s1_cals.append(float(info.get("gt_s1_cal", 0.0)))
            f5_vals.append(float(info.get("fourier", {}).get("top5_energy_ratio", 0.0)))

    xr = np.arange(len(x_labels), dtype=np.float64)
    br1 = ax_r.bar(xr - w, val_accs, w, label="Val Acc", color="#0f766e", edgecolor="#1e293b", linewidth=0.7)
    br2 = ax_r.bar(xr, s1_cals, w, label=r"$S^1$ gt_cal", color="#2563eb", edgecolor="#1e293b", linewidth=0.7)
    br3 = ax_r.bar(xr + w, f5_vals, w, label="Fourier Top-5", color="#9333ea", edgecolor="#1e293b", linewidth=0.7)

    for bar in list(br1) + list(br2) + list(br3):
        h = bar.get_height()
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 0.0) + 0.015,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0f172a",
        )

    for sep in (1.5, 3.5):
        ax_r.axvline(sep, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax_r.axhline(0.0, color="#64748b", linewidth=0.9)
    ax_r.set_xticks(xr)
    ax_r.set_xticklabels(x_labels, fontsize=8.4)
    ax_r.set_ylim(-0.08, 1.15)
    ax_r.set_ylabel("Score / Ratio", fontsize=10.0, fontweight="bold")
    ax_r.set_title(
        "Per-Body Final Diagnosis: Bit-Circuit Partial Gen vs $S^1$ Circle",
        fontsize=11.3,
        fontweight="bold",
        pad=8,
    )
    ax_r.grid(axis="y", linestyle=":", alpha=0.5)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _extract_world_profile(
    summary: Mapping[str, Any] | None,
    fallback_label: str,
    color: str,
    marker: str,
    linestyle: str,
) -> dict[str, Any] | None:
    if summary is None:
        return None
    trained = summary.get("trained_probe")
    if not isinstance(trained, Mapping) or not trained:
        return None
    fp = trained.get("fingerprint", {})
    gt = trained.get("ghost_gt_metrics", {})
    spec = [float(v) for v in fp.get("laplacian_spectrum", [])][:8]
    return {
        "label": fallback_label,
        "world_id": str(summary.get("world_id", fallback_label)),
        "color": color,
        "marker": marker,
        "linestyle": linestyle,
        "laplacian_spectrum": spec,
        "calibrated_alignment": float(trained.get("mean_calibrated_alignment", 0.0)),
        "clustering_coeff": float(fp.get("mean_clustering_coeff", 0.0)),
        "largest_component_ratio": float(fp.get("largest_component_ratio", 0.0)),
        "ghost_gt_f1": float(gt.get("f1", 0.0)),
    }


def plot_three_world_atlas_comparison(
    modular_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
    lorenz_summary: Mapping[str, Any] | None = None,
    title: str = "Three-World Ghost Atlas Comparison: Pendulum (2D) vs Lorenz (3D Chaos) vs Modular (Z_p S^1)",
) -> Path:
    """Compare Normalized Laplacian Spectra (top 8) and GhostFingerprint across up to 3 worlds.

    Safely falls back to Modular-only (or 2-world) rendering when prior world summaries are absent.
    """
    out = _ensure_parent(output_path)

    profiles: list[dict[str, Any]] = []
    p_prof = _extract_world_profile(pendulum_summary, "Pendulum (2D Cylinder)", "#2563eb", "o", "--")
    l_prof = _extract_world_profile(lorenz_summary, "Lorenz (3D Chaos)", "#dc2626", "s", "-.")
    m_prof = _extract_world_profile(modular_summary, "Modular Arith (Z_p S^1)", "#059669", "D", "-")
    if p_prof is not None:
        profiles.append(p_prof)
    if l_prof is not None:
        profiles.append(l_prof)
    if m_prof is not None:
        profiles.append(m_prof)

    fig, (ax_spec, ax_bar) = plt.subplots(1, 2, figsize=(15.6, 5.9), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left panel: Normalized Laplacian Spectrum (Top 8) ----
    all_eigs: list[float] = []
    max_len = 1
    for prof in profiles:
        spec = prof["laplacian_spectrum"]
        if not spec:
            continue
        idx = np.arange(1, len(spec) + 1)
        ax_spec.plot(
            idx,
            spec,
            color=prof["color"],
            marker=prof["marker"],
            linestyle=prof["linestyle"],
            linewidth=2.3,
            markersize=6.2,
            label=f"{prof['label']} [{prof['world_id']}]",
        )
        all_eigs.extend(spec)
        max_len = max(max_len, len(spec))

    if len(profiles) == 1:
        ax_spec.text(
            0.03,
            0.94,
            "Prior world summaries unavailable — rendering Modular standalone",
            transform=ax_spec.transAxes,
            fontsize=8.6,
            color="#64748b",
            va="top",
        )

    ax_spec.set_xticks(np.arange(1, max_len + 1))
    ax_spec.set_xlabel("Eigenvalue Index (Smallest to Largest)", fontsize=10.0, fontweight="bold")
    ax_spec.set_ylabel("Normalized Laplacian Eigenvalue", fontsize=10.0, fontweight="bold")
    ax_spec.set_title("Normalized Laplacian Spectrum (Top 8 Eigenvalues)", fontsize=11.4, fontweight="bold", pad=8)
    y_hi = max(all_eigs + [0.05]) * 1.25
    ax_spec.set_ylim(-0.005, y_hi)
    ax_spec.grid(True, linestyle=":", alpha=0.5)
    ax_spec.spines["top"].set_visible(False)
    ax_spec.spines["right"].set_visible(False)
    ax_spec.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    # ---- Right panel: GhostFingerprint Bars ----
    metric_defs = [
        ("calibrated_alignment", "Calibrated\nAlignment"),
        ("clustering_coeff", "Clustering\nCoeff"),
        ("largest_component_ratio", "Largest Comp\nRatio (LCC)"),
        ("ghost_gt_f1", "Ghost GT\nF1"),
    ]
    xb = np.arange(len(metric_defs), dtype=np.float64)
    n_worlds = max(1, len(profiles))
    width = min(0.26, 0.78 / n_worlds)
    offsets = (np.arange(n_worlds) - (n_worlds - 1) / 2.0) * width

    for w_idx, prof in enumerate(profiles):
        vals = [float(prof[mkey]) for mkey, _ in metric_defs]
        bars = ax_bar.bar(
            xb + offsets[w_idx],
            vals,
            width,
            label=prof["label"],
            color=prof["color"],
            edgecolor="#1e293b",
            linewidth=0.7,
        )
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0f172a",
            )

    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels([mlbl for _, mlbl in metric_defs], fontsize=9.0, fontweight="bold")
    ax_bar.set_ylim(0.0, 1.16)
    ax_bar.set_ylabel("Score / Ratio [0, 1]", fontsize=10.0, fontweight="bold")
    ax_bar.set_title("GhostFingerprint Structural & Alignment Comparison", fontsize=11.4, fontweight="bold", pad=8)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    eff_title = (
        title
        if len(profiles) == 3
        else f"Ghost Atlas Structural Profile ({len(profiles)} World{'s' if len(profiles) > 1 else ''} Available)"
    )
    fig.suptitle(eff_title, fontsize=12.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_grokking_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
    lorenz_summary: Mapping[str, Any] | None = None,
) -> Path:
    """Render a self-contained single-file HTML report for exp07 with Base64-embedded PNGs."""
    out = _ensure_parent(output_path)

    cfg = summary.get("config", {})
    traj = summary.get("trajectories", {})
    grok_ckpts = list(traj.get("grokking", []))
    mem_ckpts = list(traj.get("memorization", []))
    four_ctrl = summary.get("four_condition_control", {})
    final_bodies = summary.get("final_body_comparison", {})
    layer_gt = summary.get("layer_gt_metrics", {}).get("grokking", {})
    layer_conv = summary.get("layer_convergence", {}).get("grokking", {})
    trained = summary.get("trained_probe", {})
    fp = trained.get("fingerprint", {})

    # 1. Trajectory summary rows (grokking vs memorization aligned by step)
    mem_by_step = {int(c["step"]): c for c in mem_ckpts}
    traj_rows: list[str] = []
    for gc in grok_ckpts:
        step = int(gc["step"])
        mc = mem_by_step.get(step, {})
        gb = gc.get("bodies", {})
        mb = mc.get("bodies", {})
        traj_rows.append(
            "<tr>"
            f"<td><strong>{step}</strong></td>"
            f"<td>{_fmt(gb.get('transformer', {}).get('val_acc', 0.0), 3)} / {_fmt(gb.get('onehot', {}).get('val_acc', 0.0), 3)} / {_fmt(gb.get('binary', {}).get('val_acc', 0.0), 3)}</td>"
            f"<td><strong>{_fmt(gc.get('mean_calibrated_alignment', 0.0), 4)}</strong></td>"
            f"<td>{_fmt(gb.get('transformer', {}).get('gt_s1_cal', 0.0), 3)} / {_fmt(gb.get('onehot', {}).get('gt_s1_cal', 0.0), 3)} / {_fmt(gb.get('binary', {}).get('gt_s1_cal', 0.0), 3)}</td>"
            f"<td>{_fmt(mb.get('transformer', {}).get('val_acc', 0.0), 3)} / {_fmt(mb.get('onehot', {}).get('val_acc', 0.0), 3)} / {_fmt(mb.get('binary', {}).get('val_acc', 0.0), 3)}</td>"
            f"<td>{_fmt(mc.get('mean_calibrated_alignment', 0.0), 4)}</td>"
            "</tr>"
        )

    # 2. Four-condition control rows
    ctrl_rows: list[str] = []
    for key, label in (
        ("grokking", "Grokking (wd > 0)"),
        ("memorization", "Non-Grokking (wd = 0)"),
        ("rewired_er", "Rewired Null (ER)"),
        ("rewired_deg", "Rewired Null (Deg-Preserving)"),
    ):
        cd = four_ctrl.get(key, {})
        cfp = cd.get("fingerprint", {})
        cgt = cd.get("gt_s1_metrics", {})
        row_cls = " class='highlight-row'" if key == "grokking" else ""
        ctrl_rows.append(
            f"<tr{row_cls}>"
            f"<td><strong>{html.escape(label)}</strong></td>"
            f"<td>{_fmt(cd.get('ref_ghost_calibrated_alignment', 0.0), 4)}</td>"
            f"<td><strong>{_fmt(cd.get('gt_s1_calibrated_alignment', 0.0), 4)}</strong></td>"
            f"<td>{_fmt(cgt.get('f1', 0.0), 4)}</td>"
            f"<td>{_fmt(cfp.get('mean_clustering_coeff', 0.0), 4)}</td>"
            f"<td>{_fmt(cfp.get('n_edges', 0))} ({_fmt(cd.get('n_directed_edges', 0))} dir)</td>"
            "</tr>"
        )

    # 3. Binary / Per-Body wd>0 vs wd=0 diagnosis rows
    body_diag_rows: list[str] = []
    for role in ("transformer", "onehot", "binary"):
        for cond_key, cond_lbl in (("grokking", "wd > 0"), ("memorization", "wd = 0")):
            info = final_bodies.get(cond_key, {}).get(role, {})
            fm = info.get("fourier", {})
            body_diag_rows.append(
                "<tr>"
                f"<td><code>{html.escape(role)}</code> ({cond_lbl})</td>"
                f"<td>{_fmt(info.get('val_acc', 0.0), 4)}</td>"
                f"<td>{_fmt(info.get('gt_s1_cal', 0.0), 4)}</td>"
                f"<td>{_fmt(info.get('gt_t2_cal', 0.0), 4)}</td>"
                f"<td>{_fmt(info.get('ref_ghost_calibrated_alignment', 0.0), 4)}</td>"
                f"<td>{_fmt(fm.get('top5_energy_ratio', 0.0), 4)}</td>"
                f"<td>{_fmt(fm.get('ipr', 0.0), 4)}</td>"
                "</tr>"
            )

    # 4. Layer-wise T^2 -> S^1 and convergence rows
    layer_rows: list[str] = []
    for role in ("transformer", "onehot", "binary"):
        for lname, lstats in layer_gt.get(role, {}).items():
            layer_rows.append(
                "<tr>"
                f"<td><code>{html.escape(role)}.{html.escape(lname)}</code></td>"
                f"<td>{_fmt(lstats.get('gt_t2_cal', 0.0), 4)}</td>"
                f"<td><strong>{_fmt(lstats.get('gt_s1_cal', 0.0), 4)}</strong></td>"
                f"<td>{_fmt(lstats.get('fourier', {}).get('top5_energy_ratio', 0.0), 4)}</td>"
                "</tr>"
            )

    conv_rows: list[str] = []
    for pkey, pinfo in layer_conv.get("pairs", {}).items():
        bp = pinfo.get("best_layer_pair", ["?", "?"])
        conv_rows.append(
            "<tr>"
            f"<td>{html.escape(pkey.replace('__vs__', ' vs '))}</td>"
            f"<td><code>{html.escape(str(bp[0]))} &harr; {html.escape(str(bp[1]))}</code></td>"
            f"<td><strong>{_fmt(pinfo.get('calibrated_t_max', 0.0), 4)}</strong></td>"
            f"<td>{_fmt(pinfo.get('p_value', 1.0), 4)}</td>"
            "</tr>"
        )

    # 5. Three-World Comparison rows
    world_cols: list[tuple[str, Mapping[str, Any]]] = []
    if pendulum_summary is not None and pendulum_summary.get("trained_probe"):
        world_cols.append(("Pendulum (2D)", pendulum_summary))
    if lorenz_summary is not None and lorenz_summary.get("trained_probe"):
        world_cols.append(("Lorenz (3D)", lorenz_summary))
    world_cols.append(("Modular (Z_p S^1)", summary))

    world_headers = "".join(f"<th>{html.escape(lbl)}</th>" for lbl, _ in world_cols)
    def _wrow(metric_label: str, fn: Any) -> str:
        cells = "".join(f"<td>{fn(wsum)}</td>" for _, wsum in world_cols)
        return f"<tr><td><strong>{html.escape(metric_label)}</strong></td>{cells}</tr>"

    three_world_rows = "\n".join(
        [
            _wrow("World ID", lambda s: f"<code>{html.escape(str(s.get('world_id', '?')))}</code>"),
            _wrow("Calibrated Alignment", lambda s: _fmt(s.get("trained_probe", {}).get("mean_calibrated_alignment", 0.0), 4)),
            _wrow("Clustering Coeff", lambda s: _fmt(s.get("trained_probe", {}).get("fingerprint", {}).get("mean_clustering_coeff", 0.0), 4)),
            _wrow("LCC Ratio", lambda s: _fmt(s.get("trained_probe", {}).get("fingerprint", {}).get("largest_component_ratio", 0.0), 4)),
            _wrow("Ghost GT F1", lambda s: _fmt(s.get("trained_probe", {}).get("ghost_gt_metrics", {}).get("f1", 0.0), 4)),
            _wrow(
                "Laplacian Top-8",
                lambda s: "<code>[" + ", ".join(f"{float(v):.3f}" for v in s.get("trained_probe", {}).get("fingerprint", {}).get("laplacian_spectrum", [])[:8]) + "]</code>",
            ),
        ]
    )

    # Figures section (Base64 embedded)
    fig_blocks: list[str] = []
    fig_titles = {
        "01_grokking_phase_transition_dynamics": "Figure 1 — Grokking Phase Transition Dynamics (0 → Final Step)",
        "02_layer_s1_vs_t2_and_convergence": "Figure 2 — Layer-wise T² → S¹ Transition & All-Layer Convergence",
        "03_s1_circle_ghost_topology": "Figure 3 — S¹ Residue Circle 3-View Consensus Ghost Topology",
        "04_wd_vs_null_and_rewired_control": "Figure 4 — Two-Tier Null Control & Per-Body Diagnosis",
        "05_three_world_atlas_comparison": "Figure 5 — Three-World Ghost Atlas Comparison",
    }
    for fkey, fpath in figure_paths.items():
        p_obj = Path(fpath)
        if not p_obj.is_file():
            continue
        b64 = _encode_png_base64(p_obj)
        ftitle = fig_titles.get(fkey, fkey)
        fig_blocks.append(
            f"<section class='fig-card'><h3>{html.escape(ftitle)}</h3>"
            f"<img src='data:image/png;base64,{b64}' alt='{html.escape(fkey)}' /></section>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost M8B — {html.escape(str(summary.get('world_id', 'modular')))} Grokking Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 1180px; color: #0f172a; background: #f8fafc; line-height: 1.5; }}
    h1 {{ font-size: 1.75rem; border-bottom: 3px solid #2563eb; padding-bottom: 8px; }}
    h2 {{ font-size: 1.25rem; margin-top: 28px; color: #1e293b; border-left: 4px solid #2563eb; padding-left: 10px; }}
    .meta {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 18px; margin-bottom: 20px; font-size: 0.92rem; }}
    table {{ width: 100%; border-collapse: collapse; background: #ffffff; margin: 12px 0 20px; font-size: 0.88rem; box-shadow: 0 1px 2px rgba(15,23,42,0.06); }}
    th, td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
    th {{ background: #e2e8f0; font-weight: 700; }}
    tr.highlight-row {{ background: #eff6ff; }}
    .fig-card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; margin: 18px 0; }}
    .fig-card h3 {{ margin: 0 0 10px; font-size: 1.05rem; color: #1e293b; }}
    .fig-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }}
  </style>
</head>
<body>
  <h1>Project Ghost M8B — Modular Arithmetic Grokking Dynamics</h1>
  <div class="meta">
    <strong>World:</strong> <code>{html.escape(str(summary.get('world_id', '')))}</code> |
    <strong>p:</strong> {_fmt(cfg.get('p', 0))} |
    <strong>steps:</strong> {_fmt(cfg.get('steps', 0))} |
    <strong>n_eval:</strong> {_fmt(cfg.get('n_eval', 0))} (k={_fmt(cfg.get('k', 0))}) |
    <strong>Final 3-View Ghost Calibrated Alignment:</strong> <strong>{_fmt(trained.get('mean_calibrated_alignment', 0.0), 4)}</strong> |
    <strong>Undirected Edges:</strong> {_fmt(fp.get('n_edges', 0))}
  </div>

  <h2>1. Phase Transition Trajectory (wd &gt; 0 vs wd = 0)</h2>
  <table>
    <thead>
      <tr>
        <th>Step</th>
        <th>wd&gt;0 Val Acc (T / O / B)</th>
        <th>wd&gt;0 Ghost Cal Align</th>
        <th>wd&gt;0 S<sup>1</sup> gt_cal (T / O / B)</th>
        <th>wd=0 Val Acc (T / O / B)</th>
        <th>wd=0 Ghost Cal Align</th>
      </tr>
    </thead>
    <tbody>
      {"".join(traj_rows)}
    </tbody>
  </table>

  <h2>2. Final Step 4-Condition Null &amp; Rewired Control</h2>
  <table>
    <thead>
      <tr>
        <th>Condition</th>
        <th>Ref Ghost Cal Align</th>
        <th>S<sup>1</sup> gt_cal</th>
        <th>S<sup>1</sup> GT F1</th>
        <th>Clustering Coeff</th>
        <th>Undirected (Directed) Edges</th>
      </tr>
    </thead>
    <tbody>
      {"".join(ctrl_rows)}
    </tbody>
  </table>

  <h2>3. Per-Body Final Diagnosis (wd &gt; 0 vs wd = 0)</h2>
  <table>
    <thead>
      <tr>
        <th>Body (Condition)</th>
        <th>Val Acc</th>
        <th>S<sup>1</sup> gt_cal</th>
        <th>T<sup>2</sup> gt_cal</th>
        <th>Ref Ghost Cal</th>
        <th>Fourier Top-5</th>
        <th>Fourier IPR</th>
      </tr>
    </thead>
    <tbody>
      {"".join(body_diag_rows)}
    </tbody>
  </table>

  <h2>4. Layer-wise T<sup>2</sup> &rarr; S<sup>1</sup> Diagnosis &amp; All-Layer Convergence (wd &gt; 0)</h2>
  <table>
    <thead>
      <tr><th>Body.Layer</th><th>T<sup>2</sup> gt_cal</th><th>S<sup>1</sup> gt_cal</th><th>Fourier Top-5</th></tr>
    </thead>
    <tbody>
      {"".join(layer_rows)}
    </tbody>
  </table>
  <table>
    <thead>
      <tr><th>Body Pair</th><th>Best Layer Pair</th><th>Depth-Calibrated T<sub>max</sub></th><th>p-value</th></tr>
    </thead>
    <tbody>
      {"".join(conv_rows)}
    </tbody>
  </table>

  <h2>5. Three-World Ghost Atlas Comparison</h2>
  <table>
    <thead>
      <tr><th>Metric</th>{world_headers}</tr>
    </thead>
    <tbody>
      {three_world_rows}
    </tbody>
  </table>

  <h2>6. Diagnostic Figures</h2>
  {"".join(fig_blocks)}
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
