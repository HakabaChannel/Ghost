"""Phase 4 (M8C-3) Instant Grokking headless visualization & HTML observatory report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (zero imports from
``ghost.worlds``). Supports both 7-condition M8C-3 summaries and legacy 6-condition
M8C-2 summaries seamlessly.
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

_EXP_KEYS: tuple[str, str] = ("exp_a_onehot", "exp_b_transformer")

_EXP_DEFAULT_TITLES: dict[str, str] = {
    "exp_a_onehot": "Exp A: Student = One-Hot MLP (Teachers: 2x Trans + Binary)",
    "exp_b_transformer": "Exp B: Student = Transformer (Teachers: 2x OneHot + Binary)",
}

_CONTINUATION_SPECS: tuple[tuple[str, str, str, str, float], ...] = (
    ("vanilla_wd_pos", "Vanilla (wd > 0)", "#475569", "--", 2.0),
    ("vanilla_wd_zero", "Vanilla (wd = 0)", "#94a3b8", ":", 1.9),
    ("ghost_sculpt_finetune_wdpos", "Real Ghost Sculpt + FT (wd > 0)", "#059669", "-", 2.6),
    ("ghost_sculpt_finetune_wd0", "Real Ghost Sculpt + FT (wd = 0)", "#2563eb", "-.", 2.2),
    (
        "rewired_deg_null_sculpt_finetune",
        "Rewired Deg-Null Sculpt + FT (wd > 0)",
        "#dc2626",
        "--",
        2.0,
    ),
    (
        "rewired_deg_null_sculpt_finetune_wd0",
        "Rewired Deg-Null Sculpt + FT (wd = 0)",
        "#f97316",
        ":",
        2.0,
    ),
)

_SHORT_COND_LABELS: dict[str, str] = {
    "vanilla_wd_pos": "Vanilla\n(wd>0)",
    "vanilla_wd_zero": "Vanilla\n(wd=0)",
    "ghost_sculpt_finetune_wdpos": "Ghost\n(wd>0)",
    "ghost_sculpt_finetune_wd0": "Ghost\n(wd=0)",
    "rewired_deg_null_sculpt_finetune": "Rewired\nNull(wd>0)",
    "rewired_deg_null_sculpt_finetune_wd0": "Rewired\nNull(wd=0)",
}


def _active_continuation_specs(
    exps: Mapping[str, Any],
) -> list[tuple[str, str, str, str, float]]:
    """Return continuation specs, conditionally including the 7th condition when present."""
    present_keys: set[str] = set()
    for exp_key in _EXP_KEYS:
        present_keys.update(exps.get(exp_key, {}).get("conditions", {}).keys())
    return [
        spec
        for spec in _CONTINUATION_SPECS
        if spec[0] != "rewired_deg_null_sculpt_finetune_wd0" or spec[0] in present_keys
    ]


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(val: Any, digits: int = 4, none_str: str = "—") -> str:
    if val is None:
        return none_str
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return html.escape(str(val))


def _exp_title(exp_key: str, exp_data: Mapping[str, Any]) -> str:
    return str(exp_data.get("label") or _EXP_DEFAULT_TITLES.get(exp_key, exp_key))


def plot_instant_grokking_curves(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Instant Grokking: Holdout Validation Accuracy Curves After Labelless Ghost Sculpting",
) -> Path:
    """Plot 2-panel holdout val_acc curves for Exp A (One-Hot MLP) and Exp B (Transformer)."""
    out = _ensure_parent(output_path)
    exps = summary.get("experiments", {})
    cfg = summary.get("config", {})
    max_steps = int(cfg.get("finetune_steps", 5000))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharey=True, dpi=150)
    fig.patch.set_facecolor("white")

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    seen_labels: set[str] = set()

    for ax_idx, exp_key in enumerate(_EXP_KEYS):
        ax = axes[ax_idx]
        exp_data = exps.get(exp_key, {})
        conds = exp_data.get("conditions", {})

        ax.axhline(
            0.90,
            color="#0f172a",
            linestyle="--",
            linewidth=1.2,
            alpha=0.65,
            label="Grokking Threshold (0.90)",
        )

        annot_items: list[str] = []
        for cond_key, cond_label, color, lstyle, lw in _CONTINUATION_SPECS:
            c_data = conds.get(cond_key, {})
            hist = c_data.get("history", [])
            if hist:
                steps = [int(h["step"]) for h in hist]
                vals = [float(h.get("val_acc", 0.0)) for h in hist]
                ax.plot(
                    steps,
                    vals,
                    label=cond_label,
                    color=color,
                    linestyle=lstyle,
                    linewidth=lw,
                    marker="o",
                    markersize=3.6,
                    alpha=0.92,
                )
                t90 = c_data.get("time_to_grokking_90")
                sp = c_data.get("speedup_factor")
                short_name = _SHORT_COND_LABELS[cond_key].replace("\n", " ")
                if t90 is not None:
                    sp_txt = f" ({float(sp):.2f}x)" if sp is not None else ""
                    annot_items.append(f"{short_name}: @{int(t90)}{sp_txt}")
                    # Highlight crossing marker on curve
                    for st_i, v_i in zip(steps, vals):
                        if st_i == int(t90):
                            ax.scatter(
                                [st_i],
                                [v_i],
                                color=color,
                                edgecolor="#0f172a",
                                s=58,
                                zorder=6,
                                linewidth=1.0,
                            )
                            break
                else:
                    annot_items.append(f"{short_name}: >{max_steps}")

        if annot_items:
            mid = (len(annot_items) + 1) // 2
            left_col = annot_items[:mid]
            right_col = annot_items[mid:]
            col_w = max(len(s) for s in left_col) + 3
            paired_lines = [
                f"{left_col[i]:<{col_w}}{right_col[i]}" if i < len(right_col) else left_col[i]
                for i in range(len(left_col))
            ]
            ax.text(
                0.5,
                -0.18,
                "Step >= 0.90:\n" + "\n".join(paired_lines),
                transform=ax.transAxes,
                ha="center",
                va="top",
                multialignment="left",
                fontsize=7.6,
                family="monospace",
                bbox={
                    "boxstyle": "round,pad=0.4",
                    "facecolor": "#f8fafc",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.96,
                },
            )

        ax.set_title(_exp_title(exp_key, exp_data), fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xlabel("Fine-Tuning Steps (from Memorization Snapshot)", fontsize=9.8, fontweight="bold")
        if ax_idx == 0:
            ax.set_ylabel("Holdout Validation Accuracy", fontsize=9.8, fontweight="bold")
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlim(-max(10, int(max_steps * 0.02)), max_steps * 1.03)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for h_item, l_item in zip(*ax.get_legend_handles_labels()):
            if l_item not in seen_labels:
                seen_labels.add(l_item)
                legend_handles.append(h_item)
                legend_labels.append(l_item)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=4,
            fontsize=8.2,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
        )

    fig.suptitle(title, fontsize=12.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.845))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_frozen_probe_and_speedup_bars(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Immediate Frozen-Probe Gain (0-Step) and Time-to-Grokking Speedup",
) -> Path:
    """Plot 2-panel comparison: frozen probe accuracy (left) and Time-to-Grokking bars (right)."""
    out = _ensure_parent(output_path)
    exps = summary.get("experiments", {})
    cfg = summary.get("config", {})
    max_steps = int(cfg.get("finetune_steps", 5000))

    fig, (ax_probe, ax_ttg) = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.2),
        gridspec_kw={"width_ratios": [1.0, 1.48]},
        dpi=150,
    )
    fig.patch.set_facecolor("white")

    # ---- Left Panel: Frozen Classification Probe Accuracy (0 fine-tuning steps) ----
    probe_specs = (
        ("mem_snapshot", "Mem Snapshot\n(Before Sculpt)", "#64748b"),
        ("rewired_deg_null", "Rewired Deg-Null\n(0-Step Sculpt)", "#dc2626"),
        ("real_ghost_sculpt", "Real 3-View Ghost\n(0-Step Sculpt)", "#059669"),
    )
    x_exp = np.arange(len(_EXP_KEYS), dtype=np.float64)
    width = 0.24
    offsets = (np.arange(len(probe_specs)) - 1.0) * width

    for p_idx, (p_key, p_lbl, color) in enumerate(probe_specs):
        vals = []
        for ek in _EXP_KEYS:
            fp_dict = exps.get(ek, {}).get("frozen_probes", {})
            vals.append(float(fp_dict.get(p_key, {}).get("accuracy", 0.0)))
        bars = ax_probe.bar(
            x_exp + offsets[p_idx],
            vals,
            width,
            label=p_lbl.replace("\n", " "),
            color=color,
            edgecolor="#0f172a",
            linewidth=0.75,
        )
        for bar in bars:
            h = bar.get_height()
            ax_probe.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )

    ax_probe.set_xticks(x_exp)
    ax_probe.set_xticklabels(
        ["Exp A: One-Hot MLP\n(No One-Hot Teachers)", "Exp B: Transformer\n(No Trans Teachers)"],
        fontsize=9.2,
        fontweight="bold",
    )
    ax_probe.set_ylim(0.0, 1.32)
    ax_probe.set_ylabel("Holdout Frozen Linear Probe Accuracy", fontsize=9.8, fontweight="bold")
    ax_probe.set_title("Frozen Classification Probe (0 Fine-Tuning Steps)", fontsize=11.0, fontweight="bold", pad=8)
    ax_probe.grid(axis="y", linestyle=":", alpha=0.55)
    ax_probe.spines["top"].set_visible(False)
    ax_probe.spines["right"].set_visible(False)
    ax_probe.legend(loc="upper center", ncol=1, fontsize=8.1, frameon=True, facecolor="white", framealpha=0.96)

    # ---- Right Panel: Time-to-Grokking (val_acc >= 0.90) Bars ----
    active_specs = _active_continuation_specs(exps)
    x_cond = np.arange(len(active_specs), dtype=np.float64)
    bar_w = 0.36
    exp_colors = ("#0f766e", "#1d4ed8")
    exp_names = ("Exp A (One-Hot MLP)", "Exp B (Transformer)")

    for e_idx, exp_key in enumerate(_EXP_KEYS):
        conds = exps.get(exp_key, {}).get("conditions", {})
        offset = (-0.5 + e_idx) * bar_w
        heights: list[float] = []
        is_no_grok: list[bool] = []
        labels_txt: list[str] = []

        for cond_key, _, _, _, _ in active_specs:
            c_data = conds.get(cond_key, {})
            t90 = c_data.get("time_to_grokking_90")
            sp = c_data.get("speedup_factor")
            if t90 is None:
                heights.append(float(max_steps))
                is_no_grok.append(True)
                labels_txt.append(f">{max_steps}\nNo Grok")
            else:
                heights.append(float(t90))
                is_no_grok.append(False)
                if sp is not None and cond_key != "vanilla_wd_pos":
                    labels_txt.append(f"{int(t90)}\n({float(sp):.2f}x)")
                else:
                    labels_txt.append(f"{int(t90)}")

        bars = ax_ttg.bar(
            x_cond + offset,
            heights,
            bar_w,
            label=exp_names[e_idx],
            color=exp_colors[e_idx],
            edgecolor="#0f172a",
            linewidth=0.75,
            alpha=0.88,
        )
        label_nudge = -0.045 if e_idx == 0 else 0.045
        for b_i, bar in enumerate(bars):
            if is_no_grok[b_i]:
                bar.set_hatch("///")
                bar.set_alpha(0.38)
            h = bar.get_height()
            ax_ttg.text(
                bar.get_x() + bar.get_width() / 2.0 + label_nudge,
                h + max_steps * 0.02,
                labels_txt[b_i],
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#7f1d1d" if is_no_grok[b_i] else "#0f172a",
            )

    ax_ttg.set_xticks(x_cond)
    ax_ttg.set_xticklabels(
        [_SHORT_COND_LABELS[ck] for ck, _, _, _, _ in active_specs],
        fontsize=8.2,
        fontweight="bold",
    )
    ax_ttg.set_ylim(0.0, max_steps * 1.28)
    ax_ttg.set_ylabel("Steps to Holdout val_acc >= 0.90 (Lower is Better)", fontsize=9.6, fontweight="bold")
    ax_ttg.set_title("Time-to-Grokking & Speedup vs Vanilla (wd > 0)", fontsize=11.0, fontweight="bold", pad=8)
    ax_ttg.grid(axis="y", linestyle=":", alpha=0.55)
    ax_ttg.spines["top"].set_visible(False)
    ax_ttg.spines["right"].set_visible(False)
    ax_ttg.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.96)

    fig.suptitle(title, fontsize=12.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_geometry_and_fourier_shift(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Manifold Geometry (S^1 Calibrated Alignment) & Fourier Concentration Shift",
) -> Path:
    """Plot 2x2 transition trajectories: Mem Snapshot -> Post-Sculpt -> Final Finetune."""
    out = _ensure_parent(output_path)
    exps = summary.get("experiments", {})

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=150)
    fig.patch.set_facecolor("white")

    stages_x = np.array([0.0, 1.0, 2.0])
    stage_labels = ["1. Mem Snapshot\n(wd=0)", "2. Post-Sculpt\n(0-Step FT)", "3. Final\n(Post-FT)"]

    series_defs = (
        (
            "Real Ghost (wd > 0)",
            "ghost_sculpt_frozen_probe",
            "ghost_sculpt_finetune_wdpos",
            "#059669",
            "-",
            "o",
        ),
        (
            "Real Ghost (wd = 0)",
            "ghost_sculpt_frozen_probe",
            "ghost_sculpt_finetune_wd0",
            "#2563eb",
            "-.",
            "s",
        ),
        (
            "Rewired Deg-Null (wd > 0)",
            "rewired_deg_null_post_sculpt",
            "rewired_deg_null_sculpt_finetune",
            "#dc2626",
            "--",
            "^",
        ),
        (
            "Rewired Deg-Null (wd = 0)",
            "rewired_deg_null_post_sculpt",
            "rewired_deg_null_sculpt_finetune_wd0",
            "#f97316",
            ":",
            "P",
        ),
        (
            "Vanilla (wd > 0)",
            "mem_snapshot",
            "vanilla_wd_pos",
            "#475569",
            "--",
            "D",
        ),
        (
            "Vanilla (wd = 0)",
            "mem_snapshot",
            "vanilla_wd_zero",
            "#94a3b8",
            ":",
            "v",
        ),
    )

    def _extract_metric(exp_data: Mapping[str, Any], key: str, metric: str) -> float:
        if key == "mem_snapshot":
            geo = exp_data.get("mem_snapshot", {}).get("geometry", {})
        elif key == "rewired_deg_null_post_sculpt":
            geo = exp_data.get("rewired_deg_null_post_sculpt", {}).get("geometry", {})
        else:
            geo = exp_data.get("conditions", {}).get(key, {}).get("geometry", {})
        if metric == "gt_s1_cal":
            return float(geo.get("gt_s1_cal", 0.0))
        return float(geo.get("fourier", {}).get("top5_energy_ratio", 0.0))

    for row_idx, exp_key in enumerate(_EXP_KEYS):
        exp_data = exps.get(exp_key, {})
        exp_lbl = _exp_title(exp_key, exp_data)
        exp_conds = exp_data.get("conditions", {})

        for col_idx, (metric_key, ylabel, sub_title) in enumerate(
            (
                ("gt_s1_cal", "Holdout S^1 Calibrated Alignment", "S^1 Circle Geometry Shift"),
                ("fourier_top5", "Fourier Top-5 Energy Ratio", "Fourier Circle Concentration Shift"),
            )
        ):
            ax = axes[row_idx, col_idx]
            for s_label, mid_key, end_key, color, lstyle, marker in series_defs:
                if (
                    end_key == "rewired_deg_null_sculpt_finetune_wd0"
                    and end_key not in exp_conds
                ):
                    continue
                y0 = _extract_metric(exp_data, "mem_snapshot", metric_key)
                y1 = _extract_metric(exp_data, mid_key, metric_key)
                y2 = _extract_metric(exp_data, end_key, metric_key)
                ax.plot(
                    stages_x,
                    [y0, y1, y2],
                    label=s_label,
                    color=color,
                    linestyle=lstyle,
                    marker=marker,
                    markersize=6.2,
                    linewidth=2.2,
                    alpha=0.92,
                )

            ax.set_xticks(stages_x)
            ax.set_xticklabels(stage_labels, fontsize=8.8, fontweight="bold")
            ax.set_ylabel(ylabel, fontsize=9.4, fontweight="bold")
            ax.set_title(f"{exp_lbl}\n{sub_title}", fontsize=10.1, fontweight="bold", pad=7)
            if metric_key == "fourier_top5":
                ax.set_ylim(-0.03, 1.08)
            else:
                ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_teacher_ghost_and_controls(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "3-View Leave-One-Modality-Out Teacher Consensus Ghosts & Rewired Null Controls",
) -> Path:
    """Plot 2-panel teacher Ghost edge-weight distribution (2/3 vs 3/3) and S^1/CC summary."""
    out = _ensure_parent(output_path)
    exps = summary.get("experiments", {})

    fig, (ax_ew, ax_ctrl) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left Panel: Edge Weight Distribution (2/3 vs 3/3 non-degeneracy check) ----
    exp_labels = ["Exp A Teacher Ghost\n(2x Trans + Binary)", "Exp B Teacher Ghost\n(2x OneHot + Binary)"]
    frac_two_thirds: list[float] = []
    frac_three_thirds: list[float] = []
    frac_other: list[float] = []

    for exp_key in _EXP_KEYS:
        tg = exps.get(exp_key, {}).get("teacher_ghost", {})
        ewd = tg.get("edge_weight_distribution", {})
        ur = ewd.get("unique_ratios", {})
        f23 = 0.0
        f33 = 0.0
        foth = 0.0
        for w_str, info in ur.items():
            w_val = float(w_str)
            frac = float(info.get("fraction", 0.0))
            if abs(w_val - (2.0 / 3.0)) < 0.05:
                f23 += frac
            elif abs(w_val - 1.0) < 0.05:
                f33 += frac
            else:
                foth += frac
        frac_two_thirds.append(f23)
        frac_three_thirds.append(f33)
        frac_other.append(foth)

    x_ew = np.arange(len(_EXP_KEYS), dtype=np.float64)
    w_bar = 0.48
    b1 = ax_ew.bar(
        x_ew,
        frac_two_thirds,
        w_bar,
        label="2/3 Agreement (~0.6667)",
        color="#3b82f6",
        edgecolor="#0f172a",
        linewidth=0.75,
    )
    b2 = ax_ew.bar(
        x_ew,
        frac_three_thirds,
        w_bar,
        bottom=frac_two_thirds,
        label="3/3 Unanimous (1.0000)",
        color="#10b981",
        edgecolor="#0f172a",
        linewidth=0.75,
    )
    if any(v > 1e-6 for v in frac_other):
        ax_ew.bar(
            x_ew,
            frac_other,
            w_bar,
            bottom=np.array(frac_two_thirds) + np.array(frac_three_thirds),
            label="Other Weights",
            color="#f59e0b",
            edgecolor="#0f172a",
            linewidth=0.75,
        )

    for idx in range(len(_EXP_KEYS)):
        if frac_two_thirds[idx] >= 0.05:
            ax_ew.text(
                x_ew[idx],
                frac_two_thirds[idx] * 0.5,
                f"2/3: {frac_two_thirds[idx] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="white",
            )
        if frac_three_thirds[idx] >= 0.05:
            ax_ew.text(
                x_ew[idx],
                frac_two_thirds[idx] + frac_three_thirds[idx] * 0.5,
                f"3/3: {frac_three_thirds[idx] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="white",
            )
        n_edges = int(exps.get(_EXP_KEYS[idx], {}).get("teacher_ghost", {}).get("n_edges", 0))
        ax_ew.text(
            x_ew[idx],
            1.025,
            f"n_edges = {n_edges}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
        )

    ax_ew.set_xticks(x_ew)
    ax_ew.set_xticklabels(exp_labels, fontsize=9.2, fontweight="bold")
    ax_ew.set_ylim(0.0, 1.15)
    ax_ew.set_ylabel("Fraction of Consensus Edges", fontsize=9.8, fontweight="bold")
    ax_ew.set_title("Teacher Ghost Edge Weight Distribution (Non-Degeneracy)", fontsize=10.8, fontweight="bold", pad=8)
    ax_ew.grid(axis="y", linestyle=":", alpha=0.55)
    ax_ew.spines["top"].set_visible(False)
    ax_ew.spines["right"].set_visible(False)
    ax_ew.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    # ---- Right Panel: Teacher Ghost vs Rewired Null (gt_s1_cal & Clustering Coeff) ----
    groups = (
        ("Exp A\nReal Ghost", exps.get("exp_a_onehot", {}).get("teacher_ghost", {}), "#059669"),
        ("Exp A\nRewired Null", exps.get("exp_a_onehot", {}).get("rewired_deg_null_ghost", {}), "#fca5a5"),
        ("Exp B\nReal Ghost", exps.get("exp_b_transformer", {}).get("teacher_ghost", {}), "#2563eb"),
        ("Exp B\nRewired Null", exps.get("exp_b_transformer", {}).get("rewired_deg_null_ghost", {}), "#f87171"),
    )
    xg = np.arange(len(groups), dtype=np.float64)
    w_m = 0.36
    s1_vals = [float(g_dict.get("gt_s1_cal", 0.0)) for _, g_dict, _ in groups]
    cc_vals = [
        float(g_dict.get("fingerprint", {}).get("mean_clustering_coeff", 0.0))
        for _, g_dict, _ in groups
    ]

    bars_s1 = ax_ctrl.bar(
        xg - w_m / 2.0,
        s1_vals,
        w_m,
        label="S^1 Calibrated Alignment (gt_s1_cal)",
        color="#0f766e",
        edgecolor="#0f172a",
        linewidth=0.75,
    )
    bars_cc = ax_ctrl.bar(
        xg + w_m / 2.0,
        cc_vals,
        w_m,
        label="Mean Clustering Coeff (CC)",
        color="#6366f1",
        edgecolor="#0f172a",
        linewidth=0.75,
    )

    for bars in (bars_s1, bars_cc):
        for bar in bars:
            h = bar.get_height()
            h_disp = 0.0 if abs(h) < 5e-4 else h
            ax_ctrl.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + 0.015,
                f"{h_disp:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color="#0f172a",
            )

    ax_ctrl.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax_ctrl.set_xticks(xg)
    ax_ctrl.set_xticklabels([lbl for lbl, _, _ in groups], fontsize=8.8, fontweight="bold")
    y_max = max(max(s1_vals + cc_vals + [0.2]) * 1.30, 0.45)
    y_min = min(min(s1_vals + [0.0]) - 0.05, -0.05)
    ax_ctrl.set_ylim(y_min, y_max)
    ax_ctrl.set_ylabel("Score / Coefficient", fontsize=9.8, fontweight="bold")
    cfg = summary.get("config", {})
    n_gen = cfg.get("n_genesis")
    k_gen = cfg.get("k_genesis", cfg.get("k"))
    ctrl_title = (
        f"Teacher Ghost vs Rewired Null (Genesis n={int(n_gen)}, k={int(k_gen)})"
        if n_gen is not None and k_gen is not None
        else "Teacher Ghost vs Degree-Preserving Rewired Null"
    )
    ax_ctrl.set_title(ctrl_title, fontsize=10.6, fontweight="bold", pad=8)
    ax_ctrl.grid(axis="y", linestyle=":", alpha=0.55)
    ax_ctrl.spines["top"].set_visible(False)
    ax_ctrl.spines["right"].set_visible(False)
    ax_ctrl.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_instant_grokking_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained single-file HTML report with 4 Base64-embedded PNGs."""
    out = _ensure_parent(output_path)
    cfg = summary.get("config", {})
    splits = summary.get("splits", {})
    exps = summary.get("experiments", {})

    has_m8c3_cols = any(
        "speedup_vs_null" in c_data
        for ek in _EXP_KEYS
        for c_data in exps.get(ek, {}).get("conditions", {}).values()
        if isinstance(c_data, Mapping)
    )
    has_geo_diag = any(
        "teacher_ghost_geo_diagnostic" in exps.get(ek, {})
        for ek in _EXP_KEYS
    )
    version_tag = "M8C-3" if (has_m8c3_cols or has_geo_diag) else "M8C-2"

    def _build_exp_table(exp_key: str) -> str:
        exp_data = exps.get(exp_key, {})
        conds = exp_data.get("conditions", {})
        fp_map = exp_data.get("frozen_probes", {})
        rows: list[str] = []

        ordered_conds: list[tuple[str, str, str]] = [
            ("vanilla_wd_pos", "1. Vanilla (wd > 0)", "mem_snapshot"),
            ("vanilla_wd_zero", "2. Vanilla (wd = 0)", "mem_snapshot"),
            ("ghost_sculpt_frozen_probe", "3. Real Ghost Sculpt (0-Step Frozen Probe)", "real_ghost_sculpt"),
            ("ghost_sculpt_finetune_wdpos", "4. Real Ghost Sculpt + FT (wd > 0)", "real_ghost_sculpt"),
            ("ghost_sculpt_finetune_wd0", "5. Real Ghost Sculpt + FT (wd = 0)", "real_ghost_sculpt"),
            ("rewired_deg_null_sculpt_finetune", "6. Rewired Deg-Null Sculpt + FT (wd > 0)", "rewired_deg_null"),
        ]
        if "rewired_deg_null_sculpt_finetune_wd0" in conds:
            ordered_conds.append(
                (
                    "rewired_deg_null_sculpt_finetune_wd0",
                    "7. Rewired Deg-Null Sculpt + FT (wd = 0)",
                    "rewired_deg_null",
                )
            )
        for c_key, c_lbl, fp_key in ordered_conds:
            c = conds.get(c_key, {})
            geo = c.get("geometry", {})
            fourier = geo.get("fourier", {})
            health = geo.get("representation_health", {})
            probe_acc = fp_map.get(fp_key, {}).get("accuracy")
            t90 = c.get("time_to_grokking_90")
            sp = c.get("speedup_factor")
            sp_str = f"{float(sp):.2f}x" if sp is not None else "—"
            is_hi = c_key in (
                "ghost_sculpt_finetune_wdpos",
                "ghost_sculpt_finetune_wd0",
                "ghost_sculpt_frozen_probe",
            )
            row_cls = " class='highlight-row'" if is_hi else ""
            extra_cells = ""
            if has_m8c3_cols:
                sp_null = c.get("speedup_vs_null")
                sp_null_str = f"{float(sp_null):.2f}x" if sp_null is not None else "—"
                extra_cells = (
                    f"<td>{html.escape(sp_null_str)}</td>"
                    f"<td>{_fmt(c.get('peak_val_acc'), 4)}</td>"
                    f"<td>{_fmt(c.get('min_post_t90_val_acc'), 4)}</td>"
                )
            rows.append(
                f"<tr{row_cls}>"
                f"<td><strong>{html.escape(c_lbl)}</strong></td>"
                f"<td>{_fmt(probe_acc, 4)}</td>"
                f"<td>{_fmt(t90, 0, 'No Grok')}</td>"
                f"<td>{html.escape(sp_str)}</td>"
                f"{extra_cells}"
                f"<td><strong>{_fmt(c.get('final_val_acc'), 4)}</strong></td>"
                f"<td>{_fmt(geo.get('gt_s1_cal'), 4)}</td>"
                f"<td>{_fmt(fourier.get('top5_energy_ratio'), 4)}</td>"
                f"<td>{_fmt(health.get('effective_rank'), 2)}</td>"
                "</tr>"
            )
        return "\n".join(rows)

    def _build_teacher_rows() -> str:
        rows: list[str] = []
        for exp_key, exp_tag in (("exp_a_onehot", "Exp A (Student: One-Hot MLP)"), ("exp_b_transformer", "Exp B (Student: Transformer)")):
            exp_data = exps.get(exp_key, {})
            tg = exp_data.get("teacher_ghost", {})
            fp = tg.get("fingerprint", {})
            qe = tg.get("quotient_equivalence_stats", {})
            teachers = exp_data.get("teachers", [])
            t_desc = ", ".join(
                f"{t.get('architecture')}(s={t.get('seed')}, val={float(t.get('holdout_val_acc', 0.0)):.3f})"
                for t in teachers
            )
            ew_ratios = tg.get("edge_weight_distribution", {}).get("unique_ratios", {})
            ew_txt = ", ".join(
                f"{k}: {float(v.get('fraction', 0.0)) * 100:.1f}%"
                for k, v in sorted(ew_ratios.items())
            )
            extra_td = ""
            if has_geo_diag:
                qe_txt = (
                    f"d0={float(qe.get('d0_fraction', 0.0)) * 100:.1f}% / "
                    f"d1={float(qe.get('d1_fraction', 0.0)) * 100:.1f}% / "
                    f"d2+={float(qe.get('d2_plus_fraction', 0.0)) * 100:.1f}% "
                    f"(cc={_fmt(qe.get('n_connected_components'), 0)}, LCC={_fmt(qe.get('largest_component_ratio'), 3)})"
                )
                tg_geo = exp_data.get("teacher_ghost_geo_diagnostic", {})
                geo_fp = tg_geo.get("fingerprint", {})
                geo_txt = (
                    f"n={_fmt(tg_geo.get('n_anchors'), 0)}, k={_fmt(tg_geo.get('k'), 0)}, "
                    f"S1={_fmt(tg_geo.get('gt_s1_cal'), 4)}, CC={_fmt(geo_fp.get('mean_clustering_coeff'), 4)}, "
                    f"cc={_fmt(geo_fp.get('n_connected_components'), 0)}, LCC={_fmt(geo_fp.get('largest_component_ratio'), 3)}"
                )
                extra_td = f"<td>{html.escape(qe_txt)}</td><td>{html.escape(geo_txt)}</td>"
            rows.append(
                "<tr>"
                f"<td><strong>{html.escape(exp_tag)}</strong></td>"
                f"<td>{html.escape(t_desc)}</td>"
                f"<td>{_fmt(tg.get('n_sources'), 0)}</td>"
                f"<td>{html.escape(ew_txt)}</td>"
                f"<td><strong>{_fmt(tg.get('gt_s1_cal'), 4)}</strong></td>"
                f"<td>{_fmt(fp.get('mean_clustering_coeff'), 4)}</td>"
                f"{extra_td}"
                "</tr>"
            )
        return "\n".join(rows)

    extra_teacher_headers = (
        "<th>Genesis Quotient Stats (d0/d1/d2+, cc, LCC)</th>"
        "<th>Non-Degenerate Geo Diag (n_geo, k_geo)</th>"
        if has_geo_diag
        else ""
    )
    extra_exp_headers = (
        "<th>Speedup vs Null</th><th>Peak Val Acc</th><th>Min Post-T90</th>"
        if has_m8c3_cols
        else ""
    )

    fig_order = (
        ("01_instant_grokking_curves", "Figure 1: Holdout Validation Accuracy Curves (Exp A & Exp B)"),
        ("02_frozen_probe_and_speedup_bars", "Figure 2: Immediate Frozen Probe & Time-to-Grokking Speedup"),
        ("03_geometry_and_fourier_shift", "Figure 3: S^1 Geometry & Fourier Concentration Shift"),
        ("04_teacher_ghost_and_controls", "Figure 4: 3-View Teacher Consensus Ghosts & Rewired Null Controls"),
    )
    fig_blocks: list[str] = []
    for fkey, caption in fig_order:
        fpath = figure_paths.get(fkey)
        if fpath is not None and Path(fpath).is_file():
            b64 = _encode_png_base64(Path(fpath))
            fig_blocks.append(
                "<section class='card'>"
                f"<h2>{html.escape(caption)}</h2>"
                f"<img src='data:image/png;base64,{b64}' alt='{html.escape(caption)}' />"
                "</section>"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost {version_tag} — Instant Grokking Observatory Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; line-height: 1.5;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      color: #ffffff; padding: 26px 30px; border-radius: 14px; margin-bottom: 22px;
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 1.65rem; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 0.95rem; }}
    .meta-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px; margin-bottom: 22px;
    }}
    .kpi {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
      padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }}
    .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; color: #64748b; font-weight: 600; }}
    .kpi .value {{ font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
    .card {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
      padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .card h2 {{ margin: 0 0 14px 0; font-size: 1.15rem; color: #1e293b; }}
    .table-wrap {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
    tr.highlight-row {{ background: #ecfdf5; }}
    img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project Ghost Phase 4 ({version_tag}) — Instant Grokking Report</h1>
      <p>Labelless 3-View Leave-One-Modality-Out Consensus Ghost Inverse Projection from Memorization Stagnation | World: {html.escape(str(summary.get("world_id", "")))}</p>
    </header>

    <div class="meta-grid">
      <div class="kpi"><div class="label">Modulus p / Mode</div><div class="value">p={_fmt(cfg.get("p"), 0)} ({'quick' if cfg.get('quick') else 'full'})</div></div>
      <div class="kpi"><div class="label">3-Split (Train / Gen / Holdout)</div><div class="value">{_fmt(splits.get("n_train"), 0)} / {_fmt(splits.get("n_genesis"), 0)} / {_fmt(splits.get("n_holdout_val"), 0)}</div></div>
      <div class="kpi"><div class="label">Strict Disjoint Verified</div><div class="value">{'PASS (0 overlap)' if splits.get('all_disjoint') else 'CHECK'}</div></div>
      <div class="kpi"><div class="label">Mem / Sculpt / FT Steps</div><div class="value">{_fmt(cfg.get("mem_steps"), 0)} / {_fmt(cfg.get("sculpt_epochs"), 0)}ep / {_fmt(cfg.get("finetune_steps"), 0)}</div></div>
    </div>

    <section class="card">
      <h2>3-View Leave-One-Modality-Out Teacher Consensus Ghosts</h2>
      <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Experiment</th>
            <th>3 Teacher Bodies (Holdout Val Acc)</th>
            <th>Views</th>
            <th>Edge Weights (2/3 vs 3/3)</th>
            <th>Teacher S^1 Cal</th>
            <th>Clustering Coeff</th>
            {extra_teacher_headers}
          </tr>
        </thead>
        <tbody>
          {_build_teacher_rows()}
        </tbody>
      </table>
      </div>
    </section>

    <section class="card">
      <h2>Experiment A: Target Student = ModOneHotMLPBody (No One-Hot Teachers)</h2>
      <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Condition</th>
            <th>0-Step Frozen Probe</th>
            <th>Time-to-Grokking (90%)</th>
            <th>Speedup</th>
            {extra_exp_headers}
            <th>Final Holdout Val Acc</th>
            <th>S^1 Cal</th>
            <th>Fourier Top-5</th>
            <th>Eff Rank</th>
          </tr>
        </thead>
        <tbody>
          {_build_exp_table("exp_a_onehot")}
        </tbody>
      </table>
      </div>
    </section>

    <section class="card">
      <h2>Experiment B: Target Student = ModTransformerBody (No Transformer Teachers)</h2>
      <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Condition</th>
            <th>0-Step Frozen Probe</th>
            <th>Time-to-Grokking (90%)</th>
            <th>Speedup</th>
            {extra_exp_headers}
            <th>Final Holdout Val Acc</th>
            <th>S^1 Cal</th>
            <th>Fourier Top-5</th>
            <th>Eff Rank</th>
          </tr>
        </thead>
        <tbody>
          {_build_exp_table("exp_b_transformer")}
        </tbody>
      </table>
      </div>
    </section>

    {"".join(fig_blocks)}
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
