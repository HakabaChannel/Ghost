"""Two-world labelless Ghost inverse-projection (Genesis) visualization & HTML report (M7B, R7B-1).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (no imports from
``ghost.worlds``).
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

_COLOR_UNTRAINED = "#64748b"
_COLOR_NULL = "#dc2626"
_COLOR_REAL_MID = "#0f766e"
_COLOR_REAL_LATENT = "#2563eb"
_COLOR_PENDULUM = "#7c3aed"
_COLOR_LORENZ = "#ea580c"


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(val: Any, digits: int = 4) -> str:
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return html.escape(str(val))


def _resolve_experiment_blocks(
    summary: Mapping[str, Any],
) -> list[tuple[str, str, Mapping[str, Any], str]]:
    """Return ordered list of ``(key, display_title, exp_dict, mid_cond_key)``."""
    blocks: list[tuple[str, str, Mapping[str, Any], str]] = []
    if "experiment_a_numeric_seq_to_vision_cnn" in summary:
        blocks.append(
            (
                "experiment_a_numeric_seq_to_vision_cnn",
                "Exp A: Numeric + Seq(seq_2) -> VisionCNN (2D x-z Image)",
                summary["experiment_a_numeric_seq_to_vision_cnn"],
                "real_ghost_conv_3",
            )
        )
    if "experiment_b_numeric_vision_to_history_seq" in summary:
        blocks.append(
            (
                "experiment_b_numeric_vision_to_history_seq",
                "Exp B: Numeric + Vision -> HistorySeq (1D x(t) Takens)",
                summary["experiment_b_numeric_vision_to_history_seq"],
                "real_ghost_seq_2",
            )
        )
    if not blocks:
        raise ValueError(
            "summary does not contain expected exp04 experiment keys "
            "('experiment_a_numeric_seq_to_vision_cnn' / 'experiment_b_numeric_vision_to_history_seq')."
        )
    return blocks


def plot_three_condition_control(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7B Lorenz 3D Chaos Genesis: 3-Condition Control (ref_cal, gt_cal & Linear Probe R^2)",
) -> Path:
    """Plot 3-condition control (untrained / shuffled_null / real_ghost) for Exp A and Exp B.

    Highlights explicit deltas against ``shuffled_null_ghost`` to prevent the initial-geometry trap.
    """
    out = _ensure_parent(output_path)
    blocks = _resolve_experiment_blocks(summary)

    fig, axes = plt.subplots(1, len(blocks), figsize=(8.2 * len(blocks), 6.2), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    metric_specs = [
        ("ref_cal\n(Teacher Ghost)", "ref_ghost_calibrated_alignment"),
        ("gt_cal\n(vs 3D GT)", "gt_calibrated_alignment"),
        ("Frozen Probe\nHoldout R^2", "linear_probe_r2"),
    ]
    x = np.arange(len(metric_specs), dtype=np.float64)

    for col_idx, (_, panel_title, exp_data, mid_key) in enumerate(blocks):
        ax = axes[0, col_idx]
        conds = exp_data["conditions"]

        cond_entries: list[tuple[str, str, str, Mapping[str, Any]]] = [
            ("untrained", "Untrained", _COLOR_UNTRAINED, conds["untrained"]["primary_metrics"]),
            (
                "shuffled_null_ghost",
                "Shuffled Null Ghost",
                _COLOR_NULL,
                conds["shuffled_null_ghost"]["primary_metrics"],
            ),
        ]
        if mid_key in conds:
            mid_layer = str(conds[mid_key].get("target_layer", mid_key))
            cond_entries.append(
                (mid_key, f"Real Ghost ({mid_layer})", _COLOR_REAL_MID, conds[mid_key]["primary_metrics"])
            )
        if "real_ghost_latent" in conds:
            cond_entries.append(
                (
                    "real_ghost_latent",
                    "Real Ghost (latent)",
                    _COLOR_REAL_LATENT,
                    conds["real_ghost_latent"]["primary_metrics"],
                )
            )

        n_bars = len(cond_entries)
        width = 0.78 / float(n_bars)
        null_metrics = conds["shuffled_null_ghost"]["primary_metrics"]

        all_vals: list[float] = []
        for b_idx, (c_key, c_label, color, m_dict) in enumerate(cond_entries):
            vals = [float(m_dict[m_key]) for _, m_key in metric_specs]
            all_vals.extend(vals)
            offset = (b_idx - (n_bars - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width * 0.94,
                label=c_label,
                color=color,
                edgecolor="#0f172a",
                linewidth=0.75,
                alpha=0.92,
            )
            for m_idx, (bar, (_, m_key)) in enumerate(zip(bars, metric_specs)):
                h = bar.get_height()
                y_pos = max(h, 0.0) + 0.02
                if c_key.startswith("real_ghost"):
                    delta_null = h - float(null_metrics[m_key])
                    lbl = f"{h:.3f}\n({delta_null:+.2f})"
                else:
                    lbl = f"{h:.3f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if c_key.startswith("real_ghost") else "normal",
                    color="#0f172a",
                )

        y_min = min(0.0, min(all_vals) - 0.08)
        y_max = max(1.05, max(all_vals) + 0.22)
        ax.axhline(0.0, color="#334155", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metric_specs], fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Holdout Score (unseen eval_anchors)", fontsize=9.8, fontweight="bold")
        ax.set_ylim(y_min, y_max)
        ax.set_title(
            f"{panel_title}\n(Parentheses show delta vs Shuffled Null Ghost)",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_layer_injection_ablation(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7B Layer-Injection Ablation: Intermediate (conv_3 / seq_2) vs Final (latent) Across All Layers",
) -> Path:
    """Compare intermediate-layer vs final-latent injection across every exposed layer."""
    out = _ensure_parent(output_path)
    blocks = _resolve_experiment_blocks(summary)

    fig, axes = plt.subplots(len(blocks), 3, figsize=(16.5, 4.9 * len(blocks)), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    metric_panels = [
        ("Frozen Linear Probe R^2 (Higher = Better)", "linear_probe_r2", "Holdout R^2"),
        ("Frozen Linear Probe MSE (Lower = Better)", "linear_probe_mse", "Holdout MSE"),
        ("Teacher Ghost ref_cal (Higher = Better)", "ref_ghost_calibrated_alignment", "ref_cal"),
    ]

    for row_idx, (_, exp_title, exp_data, mid_key) in enumerate(blocks):
        conds = exp_data["conditions"]
        layer_order = list(conds["untrained"]["all_layers"].keys())
        xs = np.arange(len(layer_order), dtype=np.float64)
        mid_layer = str(conds[mid_key]["target_layer"]) if mid_key in conds else layer_order[-2]

        series_specs: list[tuple[str, str, str, str, str]] = [
            ("untrained", "Untrained", _COLOR_UNTRAINED, ":", "o"),
            ("shuffled_null_ghost", "Shuffled Null", _COLOR_NULL, "--", "x"),
        ]
        if mid_key in conds:
            series_specs.append((mid_key, f"Real Ghost ({mid_layer})", _COLOR_REAL_MID, "-", "s"))
        if "real_ghost_latent" in conds:
            series_specs.append(("real_ghost_latent", "Real Ghost (latent)", _COLOR_REAL_LATENT, "-", "D"))

        for col_idx, (m_title, m_key, y_lbl) in enumerate(metric_panels):
            ax = axes[row_idx, col_idx]
            for c_key, c_label, color, ls, marker in series_specs:
                all_layers = conds[c_key]["all_layers"]
                ys = [float(all_layers[lname][m_key]) for lname in layer_order]
                lw = 2.4 if c_key.startswith("real_ghost") else 1.5
                ms = 6.5 if c_key.startswith("real_ghost") else 5.0
                ax.plot(
                    xs,
                    ys,
                    label=c_label,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=lw,
                    markersize=ms,
                    alpha=0.95 if c_key.startswith("real_ghost") else 0.78,
                )
                # Annotate injected layer value for real_ghost curves.
                if c_key.startswith("real_ghost"):
                    inj_layer = str(conds[c_key]["target_layer"])
                    if inj_layer in layer_order:
                        inj_idx = layer_order.index(inj_layer)
                        ax.scatter(
                            [xs[inj_idx]],
                            [ys[inj_idx]],
                            s=110,
                            facecolors="none",
                            edgecolors=color,
                            linewidths=2.0,
                            zorder=6,
                        )
                        ax.annotate(
                            f"{ys[inj_idx]:.3f}",
                            xy=(xs[inj_idx], ys[inj_idx]),
                            xytext=(0, 8 if c_key == mid_key else -14),
                            textcoords="offset points",
                            ha="center",
                            fontsize=7.8,
                            fontweight="bold",
                            color=color,
                        )

            if mid_layer in layer_order:
                ax.axvline(layer_order.index(mid_layer), color=_COLOR_REAL_MID, linestyle=":", alpha=0.35)
            ax.set_xticks(xs)
            ax.set_xticklabels(layer_order, fontsize=9.2, fontweight="bold")
            ax.set_ylabel(y_lbl, fontsize=9.2, fontweight="bold")
            if row_idx == 0:
                ax.set_title(m_title, fontsize=10.2, fontweight="bold", pad=8)
            else:
                ax.set_title(f"{exp_title.split(':')[0]} — {m_title}", fontsize=9.6, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.text(
                    0.02,
                    0.97,
                    exp_title,
                    transform=ax.transAxes,
                    fontsize=8.0,
                    fontweight="bold",
                    color="#1e293b",
                    va="top",
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
                )
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if col_idx == 2:
                ax.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_loss_and_rank_health(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "M7B Genesis Optimization Health: Inverse-Projection Loss Curves & Effective Rank",
) -> Path:
    """Plot left: real vs shuffled_null loss_history; right: effective_rank & collapse status."""
    out = _ensure_parent(output_path)
    blocks = _resolve_experiment_blocks(summary)

    fig, axes = plt.subplots(len(blocks), 2, figsize=(15.4, 4.7 * len(blocks)), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    for row_idx, (_, exp_title, exp_data, mid_key) in enumerate(blocks):
        conds = exp_data["conditions"]
        ax_loss = axes[row_idx, 0]
        ax_rank = axes[row_idx, 1]

        # ---- Left panel: Loss history curves ----
        loss_specs: list[tuple[str, str, str, str]] = [
            ("shuffled_null_ghost", "Shuffled Null Ghost", _COLOR_NULL, "--"),
        ]
        if mid_key in conds:
            mid_layer = str(conds[mid_key]["target_layer"])
            loss_specs.append((mid_key, f"Real Ghost ({mid_layer})", _COLOR_REAL_MID, "-"))
        if "real_ghost_latent" in conds:
            loss_specs.append(("real_ghost_latent", "Real Ghost (latent)", _COLOR_REAL_LATENT, "-"))

        for c_key, c_label, color, ls in loss_specs:
            gres = conds[c_key].get("genesis_result", {})
            hist = [float(v) for v in gres.get("loss_history", [])]
            if not hist:
                continue
            epochs_x = np.arange(1, len(hist) + 1, dtype=np.int64)
            ax_loss.plot(
                epochs_x,
                hist,
                label=f"{c_label} ({hist[0]:.2f} -> {hist[-1]:.2f})",
                color=color,
                linestyle=ls,
                linewidth=2.1,
                alpha=0.92,
            )

        ax_loss.set_xlabel("Sculpting Epoch", fontsize=9.4, fontweight="bold")
        ax_loss.set_ylabel("Total Genesis Loss (InfoNCE + VICReg)", fontsize=9.4, fontweight="bold")
        ax_loss.set_title(f"{exp_title}\nLoss Convergence (Real vs Shuffled Null)", fontsize=10.0, fontweight="bold")
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.spines["top"].set_visible(False)
        ax_loss.spines["right"].set_visible(False)
        ax_loss.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

        # ---- Right panel: Effective rank & collapse status ----
        rank_entries: list[tuple[str, str, float, bool]] = [
            (
                "Untrained",
                _COLOR_UNTRAINED,
                float(conds["untrained"]["primary_metrics"]["effective_rank"]),
                bool(conds["untrained"]["primary_metrics"]["is_collapsed"]),
            ),
            (
                "Shuffled\nNull",
                _COLOR_NULL,
                float(conds["shuffled_null_ghost"]["primary_metrics"]["effective_rank"]),
                bool(conds["shuffled_null_ghost"]["primary_metrics"]["is_collapsed"]),
            ),
        ]
        if mid_key in conds:
            mid_layer = str(conds[mid_key]["target_layer"])
            rank_entries.append(
                (
                    f"Real Ghost\n({mid_layer})",
                    _COLOR_REAL_MID,
                    float(conds[mid_key]["primary_metrics"]["effective_rank"]),
                    bool(conds[mid_key]["primary_metrics"]["is_collapsed"]),
                )
            )
        if "real_ghost_latent" in conds:
            rank_entries.append(
                (
                    "Real Ghost\n(latent)",
                    _COLOR_REAL_LATENT,
                    float(conds["real_ghost_latent"]["primary_metrics"]["effective_rank"]),
                    bool(conds["real_ghost_latent"]["primary_metrics"]["is_collapsed"]),
                )
            )

        xr = np.arange(len(rank_entries), dtype=np.float64)
        eranks = [e[2] for e in rank_entries]
        bars = ax_rank.bar(
            xr,
            eranks,
            width=0.58,
            color=[e[1] for e in rank_entries],
            edgecolor="#0f172a",
            linewidth=0.8,
            alpha=0.92,
        )
        ax_rank.axhline(2.0, color="#b91c1c", linestyle=":", linewidth=1.4, label="Non-Collapse Floor (erank = 2.0)")

        y_hi = max(eranks + [4.0]) * 1.28
        for bar, (_, _, erank_val, collapsed) in zip(bars, rank_entries):
            status = "COLLAPSED" if collapsed else "OK"
            badge_color = "#b91c1c" if collapsed else "#047857"
            ax_rank.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + y_hi * 0.025,
                f"{erank_val:.2f}\n[{status}]",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=badge_color,
            )

        ax_rank.set_xticks(xr)
        ax_rank.set_xticklabels([e[0] for e in rank_entries], fontsize=8.8, fontweight="bold")
        ax_rank.set_ylabel("Spectral Effective Rank (eval_anchors)", fontsize=9.4, fontweight="bold")
        ax_rank.set_ylim(0.0, y_hi)
        ax_rank.set_title(
            f"{exp_title.split(':')[0]}: Effective Rank & Collapse Diagnostics",
            fontsize=10.0,
            fontweight="bold",
        )
        ax_rank.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_rank.spines["top"].set_visible(False)
        ax_rank.spines["right"].set_visible(False)
        ax_rank.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _extract_cross_world_records(
    lorenz_summary: Mapping[str, Any],
    pendulum_summary: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Build unified per-experiment rows and mid-vs-latent ablation rows across both worlds."""
    records: list[dict[str, Any]] = []
    layer_deltas: list[dict[str, Any]] = []
    has_pendulum = False

    if pendulum_summary is not None:
        p_exp_a = pendulum_summary.get("experiment_a_vision_seq_to_numeric_mlp")
        p_exp_b = pendulum_summary.get("experiment_b_numeric_seq_to_vision_cnn")
        if isinstance(p_exp_a, Mapping) and "conditions" in p_exp_a:
            has_pendulum = True
            c_a = p_exp_a["conditions"]
            u_m = c_a["untrained"]["primary_metrics"]
            n_m = c_a["shuffled_null_ghost"]["primary_metrics"]
            r_l2 = c_a["real_ghost_layer_2"]["primary_metrics"]
            records.append(
                {
                    "label": "Pendulum\nMLP (layer_2)",
                    "world": "pendulum",
                    "untrained_ref": float(u_m["ref_ghost_calibrated_alignment"]),
                    "null_ref": float(n_m["ref_ghost_calibrated_alignment"]),
                    "real_ref": float(r_l2["ref_ghost_calibrated_alignment"]),
                    "untrained_r2": float(u_m["linear_probe_r2"]),
                    "null_r2": float(n_m["linear_probe_r2"]),
                    "real_r2": float(r_l2["linear_probe_r2"]),
                }
            )
            if "real_ghost_latent" in c_a:
                r_lat = c_a["real_ghost_latent"]["primary_metrics"]
                layer_deltas.append(
                    {
                        "label": "Pendulum\nMLP\n(layer_2 - latent)",
                        "world": "pendulum",
                        "delta_ref_cal": float(r_l2["ref_ghost_calibrated_alignment"])
                        - float(r_lat["ref_ghost_calibrated_alignment"]),
                        "delta_r2": float(r_l2["linear_probe_r2"]) - float(r_lat["linear_probe_r2"]),
                    }
                )
        if isinstance(p_exp_b, Mapping) and "conditions" in p_exp_b:
            has_pendulum = True
            c_b = p_exp_b["conditions"]
            u_m = c_b["untrained"]["primary_metrics"]
            n_m = c_b["shuffled_null_ghost"]["primary_metrics"]
            r_m = c_b["real_ghost"]["primary_metrics"]
            records.append(
                {
                    "label": "Pendulum\nVisionCNN (latent)",
                    "world": "pendulum",
                    "untrained_ref": float(u_m["ref_ghost_calibrated_alignment"]),
                    "null_ref": float(n_m["ref_ghost_calibrated_alignment"]),
                    "real_ref": float(r_m["ref_ghost_calibrated_alignment"]),
                    "untrained_r2": float(u_m["linear_probe_r2"]),
                    "null_r2": float(n_m["linear_probe_r2"]),
                    "real_r2": float(r_m["linear_probe_r2"]),
                }
            )

    l_exp_a = lorenz_summary.get("experiment_a_numeric_seq_to_vision_cnn")
    if isinstance(l_exp_a, Mapping) and "conditions" in l_exp_a:
        c_a = l_exp_a["conditions"]
        u_m = c_a["untrained"]["primary_metrics"]
        n_m = c_a["shuffled_null_ghost"]["primary_metrics"]
        r_mid = c_a["real_ghost_conv_3"]["primary_metrics"]
        r_lat = c_a["real_ghost_latent"]["primary_metrics"]
        records.append(
            {
                "label": "Lorenz\nVisionCNN (conv_3)",
                "world": "lorenz",
                "untrained_ref": float(c_a["untrained"]["all_layers"]["conv_3"]["ref_ghost_calibrated_alignment"]),
                "null_ref": float(
                    c_a["shuffled_null_ghost"]["all_layers"]["conv_3"]["ref_ghost_calibrated_alignment"]
                ),
                "real_ref": float(r_mid["ref_ghost_calibrated_alignment"]),
                "untrained_r2": float(c_a["untrained"]["all_layers"]["conv_3"]["linear_probe_r2"]),
                "null_r2": float(c_a["shuffled_null_ghost"]["all_layers"]["conv_3"]["linear_probe_r2"]),
                "real_r2": float(r_mid["linear_probe_r2"]),
            }
        )
        records.append(
            {
                "label": "Lorenz\nVisionCNN (latent)",
                "world": "lorenz",
                "untrained_ref": float(u_m["ref_ghost_calibrated_alignment"]),
                "null_ref": float(n_m["ref_ghost_calibrated_alignment"]),
                "real_ref": float(r_lat["ref_ghost_calibrated_alignment"]),
                "untrained_r2": float(u_m["linear_probe_r2"]),
                "null_r2": float(n_m["linear_probe_r2"]),
                "real_r2": float(r_lat["linear_probe_r2"]),
            }
        )
        layer_deltas.append(
            {
                "label": "Lorenz\nVisionCNN\n(conv_3 - latent)",
                "world": "lorenz",
                "delta_ref_cal": float(r_mid["ref_ghost_calibrated_alignment"])
                - float(r_lat["ref_ghost_calibrated_alignment"]),
                "delta_r2": float(r_mid["linear_probe_r2"]) - float(r_lat["linear_probe_r2"]),
            }
        )

    l_exp_b = lorenz_summary.get("experiment_b_numeric_vision_to_history_seq")
    if isinstance(l_exp_b, Mapping) and "conditions" in l_exp_b:
        c_b = l_exp_b["conditions"]
        u_m = c_b["untrained"]["primary_metrics"]
        n_m = c_b["shuffled_null_ghost"]["primary_metrics"]
        r_mid = c_b["real_ghost_seq_2"]["primary_metrics"]
        r_lat = c_b["real_ghost_latent"]["primary_metrics"]
        records.append(
            {
                "label": "Lorenz\nHistorySeq (seq_2)",
                "world": "lorenz",
                "untrained_ref": float(c_b["untrained"]["all_layers"]["seq_2"]["ref_ghost_calibrated_alignment"]),
                "null_ref": float(
                    c_b["shuffled_null_ghost"]["all_layers"]["seq_2"]["ref_ghost_calibrated_alignment"]
                ),
                "real_ref": float(r_mid["ref_ghost_calibrated_alignment"]),
                "untrained_r2": float(c_b["untrained"]["all_layers"]["seq_2"]["linear_probe_r2"]),
                "null_r2": float(c_b["shuffled_null_ghost"]["all_layers"]["seq_2"]["linear_probe_r2"]),
                "real_r2": float(r_mid["linear_probe_r2"]),
            }
        )
        records.append(
            {
                "label": "Lorenz\nHistorySeq (latent)",
                "world": "lorenz",
                "untrained_ref": float(u_m["ref_ghost_calibrated_alignment"]),
                "null_ref": float(n_m["ref_ghost_calibrated_alignment"]),
                "real_ref": float(r_lat["ref_ghost_calibrated_alignment"]),
                "untrained_r2": float(u_m["linear_probe_r2"]),
                "null_r2": float(n_m["linear_probe_r2"]),
                "real_r2": float(r_lat["linear_probe_r2"]),
            }
        )
        layer_deltas.append(
            {
                "label": "Lorenz\nHistorySeq\n(seq_2 - latent)",
                "world": "lorenz",
                "delta_ref_cal": float(r_mid["ref_ghost_calibrated_alignment"])
                - float(r_lat["ref_ghost_calibrated_alignment"]),
                "delta_r2": float(r_mid["linear_probe_r2"]) - float(r_lat["linear_probe_r2"]),
            }
        )

    if not records:
        raise ValueError("lorenz_summary does not contain valid M7B experiment condition metrics.")
    return records, layer_deltas, has_pendulum


def plot_cross_world_genesis_comparison(
    lorenz_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
    title: str = "Cross-World Labelless Genesis Comparison: Pendulum (2D Integrable) vs Lorenz (3D Chaos)",
) -> Path:
    """Compare labelless inverse-projection gains across Pendulum (exp03) and Lorenz (exp04).

    Gracefully falls back to a clean Lorenz-only visualization when ``pendulum_summary`` is ``None``.
    """
    out = _ensure_parent(output_path)
    records, layer_deltas, has_pendulum = _extract_cross_world_records(lorenz_summary, pendulum_summary)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6), dpi=150)
    fig.patch.set_facecolor("white")

    ax_gain = axes[0, 0]
    ax_r2 = axes[0, 1]
    ax_abs = axes[1, 0]
    ax_delta = axes[1, 1]

    x = np.arange(len(records), dtype=np.float64)
    labels = [r["label"] for r in records]

    # ---- Panel 1: ref_cal Gain over Untrained & Margin over Shuffled Null ----
    gain_untrained = [r["real_ref"] - r["untrained_ref"] for r in records]
    margin_null = [r["real_ref"] - r["null_ref"] for r in records]
    w1 = 0.36
    b_g = ax_gain.bar(
        x - w1 / 2.0,
        gain_untrained,
        w1,
        label="Gain vs Untrained (real - untrained)",
        color=_COLOR_REAL_LATENT,
        edgecolor="#0f172a",
        linewidth=0.7,
        alpha=0.92,
    )
    b_n = ax_gain.bar(
        x + w1 / 2.0,
        margin_null,
        w1,
        label="Margin vs Shuffled Null (real - null)",
        color=_COLOR_REAL_MID,
        edgecolor="#0f172a",
        linewidth=0.7,
        alpha=0.92,
    )
    for bars in (b_g, b_n):
        for bar in bars:
            h = bar.get_height()
            ax_gain.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + (0.015 if h >= 0.0 else -0.045),
                f"{h:+.2f}",
                ha="center",
                va="bottom" if h >= 0.0 else "top",
                fontsize=7.6,
                fontweight="bold",
                color="#0f172a",
            )
    ax_gain.axhline(0.0, color="#334155", linewidth=0.9)
    ax_gain.set_xticks(x)
    ax_gain.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax_gain.set_ylabel("Delta ref_cal", fontsize=9.4, fontweight="bold")
    y_lo_g = min(0.0, min(gain_untrained + margin_null) - 0.10)
    y_hi_g = max(0.30, max(gain_untrained + margin_null) + 0.16)
    ax_gain.set_ylim(y_lo_g, y_hi_g)
    ax_gain.set_title("Teacher Ghost ref_cal Improvement & Null Margin", fontsize=10.5, fontweight="bold")
    ax_gain.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_gain.spines["top"].set_visible(False)
    ax_gain.spines["right"].set_visible(False)
    ax_gain.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    if not has_pendulum:
        ax_gain.text(
            0.02,
            0.96,
            "Pendulum exp03 summary not provided — showing Lorenz standalone",
            transform=ax_gain.transAxes,
            fontsize=8.2,
            color="#64748b",
            va="top",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    # ---- Panel 2: Frozen Linear Probe R^2 (Untrained vs Null vs Real) ----
    w2 = 0.25
    r2_u = [r["untrained_r2"] for r in records]
    r2_n = [r["null_r2"] for r in records]
    r2_r = [r["real_r2"] for r in records]
    ax_r2.bar(x - w2, r2_u, w2, label="Untrained", color=_COLOR_UNTRAINED, edgecolor="#0f172a", linewidth=0.6)
    ax_r2.bar(x, r2_n, w2, label="Shuffled Null", color=_COLOR_NULL, edgecolor="#0f172a", linewidth=0.6)
    b_r2_real = ax_r2.bar(
        x + w2, r2_r, w2, label="Real Ghost", color=_COLOR_REAL_LATENT, edgecolor="#0f172a", linewidth=0.6
    )
    for bar in b_r2_real:
        h = bar.get_height()
        ax_r2.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 0.0) + 0.02,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
        )
    ax_r2.axhline(0.0, color="#334155", linewidth=0.9)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax_r2.set_ylabel("Frozen Probe Holdout R^2", fontsize=9.4, fontweight="bold")
    ax_r2.set_ylim(min(-0.15, min(r2_u + r2_n + r2_r) - 0.08), max(1.12, max(r2_r) + 0.16))
    ax_r2.set_title("Unseen Holdout Frozen Linear Probe R^2", fontsize=10.5, fontweight="bold")
    ax_r2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_r2.spines["top"].set_visible(False)
    ax_r2.spines["right"].set_visible(False)
    ax_r2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # ---- Panel 3: Absolute ref_cal (Untrained vs Null vs Real) ----
    ref_u = [r["untrained_ref"] for r in records]
    ref_n = [r["null_ref"] for r in records]
    ref_r = [r["real_ref"] for r in records]
    ax_abs.bar(x - w2, ref_u, w2, label="Untrained", color=_COLOR_UNTRAINED, edgecolor="#0f172a", linewidth=0.6)
    ax_abs.bar(x, ref_n, w2, label="Shuffled Null", color=_COLOR_NULL, edgecolor="#0f172a", linewidth=0.6)
    b_ref_real = ax_abs.bar(
        x + w2, ref_r, w2, label="Real Ghost", color=_COLOR_REAL_MID, edgecolor="#0f172a", linewidth=0.6
    )
    for bar in b_ref_real:
        h = bar.get_height()
        ax_abs.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 0.0) + 0.02,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
        )
    ax_abs.axhline(0.0, color="#334155", linewidth=0.9)
    ax_abs.set_xticks(x)
    ax_abs.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax_abs.set_ylabel("Teacher Ghost ref_cal", fontsize=9.4, fontweight="bold")
    ax_abs.set_ylim(min(0.0, min(ref_u + ref_n) - 0.05), max(1.0, max(ref_r) + 0.16))
    ax_abs.set_title("Absolute Teacher Ghost Reproduction (ref_cal)", fontsize=10.5, fontweight="bold")
    ax_abs.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_abs.spines["top"].set_visible(False)
    ax_abs.spines["right"].set_visible(False)
    ax_abs.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # ---- Panel 4: Intermediate Layer vs Final Latent Effect (mid - latent) ----
    xd = np.arange(len(layer_deltas), dtype=np.float64)
    d_ref = [d["delta_ref_cal"] for d in layer_deltas]
    d_r2 = [d["delta_r2"] for d in layer_deltas]
    w4 = 0.34
    b_dref = ax_delta.bar(
        xd - w4 / 2.0,
        d_ref,
        w4,
        label="Delta ref_cal (mid - latent)",
        color=_COLOR_PENDULUM,
        edgecolor="#0f172a",
        linewidth=0.7,
        alpha=0.9,
    )
    b_dr2 = ax_delta.bar(
        xd + w4 / 2.0,
        d_r2,
        w4,
        label="Delta Probe R^2 (mid - latent)",
        color=_COLOR_LORENZ,
        edgecolor="#0f172a",
        linewidth=0.7,
        alpha=0.9,
    )
    for bars in (b_dref, b_dr2):
        for bar in bars:
            h = bar.get_height()
            ax_delta.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + (0.012 if h >= 0.0 else -0.025),
                f"{h:+.3f}",
                ha="center",
                va="bottom" if h >= 0.0 else "top",
                fontsize=8.0,
                fontweight="bold",
                color="#0f172a",
            )
    ax_delta.axhline(0.0, color="#334155", linewidth=1.0)
    ax_delta.set_xticks(xd)
    ax_delta.set_xticklabels([d["label"] for d in layer_deltas], fontsize=8.4, fontweight="bold")
    ax_delta.set_ylabel("Intermediate - Latent Advantage", fontsize=9.4, fontweight="bold")
    all_d = d_ref + d_r2 + [0.05, -0.05]
    span = max(abs(min(all_d)), abs(max(all_d))) * 1.45 + 0.03
    ax_delta.set_ylim(-span, span)
    ax_delta.set_title("Intermediate-Layer vs Final-Latent Injection Effect", fontsize=10.5, fontweight="bold")
    ax_delta.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_delta.spines["top"].set_visible(False)
    ax_delta.spines["right"].set_visible(False)
    ax_delta.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_genesis_html_report(
    lorenz_summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
    *,
    pendulum_summary: Mapping[str, Any] | None = None,
) -> Path:
    """Render a self-contained single-file HTML dashboard with Base64-embedded PNGs."""
    out = _ensure_parent(output_path)
    split = lorenz_summary["split"]
    teachers = lorenz_summary["teachers"]

    teacher_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(bid)}</code></td>"
        f"<td>{html.escape(str(info['modality']))}</td>"
        f"<td>{_fmt(info['holdout_r2'])}</td>"
        f"<td>{_fmt(info['holdout_mse'])}</td>"
        "</tr>"
        for bid, info in teachers.items()
    )

    def _build_exp_table_rows(exp_data: Mapping[str, Any], cond_order: tuple[str, ...]) -> str:
        conds = exp_data["conditions"]
        null_ref = float(conds["shuffled_null_ghost"]["primary_metrics"]["ref_ghost_calibrated_alignment"])
        rows: list[str] = []
        for c_key in cond_order:
            if c_key not in conds:
                continue
            c = conds[c_key]
            m = c["primary_metrics"]
            t_layer = str(c.get("target_layer", "-"))
            ref_val = float(m["ref_ghost_calibrated_alignment"])
            delta_null = ref_val - null_ref
            rows.append(
                "<tr>"
                f"<td><strong>{html.escape(c_key)}</strong></td>"
                f"<td><code>{html.escape(t_layer)}</code></td>"
                f"<td><strong>{_fmt(ref_val)}</strong> ({delta_null:+.4f})</td>"
                f"<td>{_fmt(m['gt_calibrated_alignment'])}</td>"
                f"<td>{_fmt(m['gt_f1'])}</td>"
                f"<td><strong>{_fmt(m['linear_probe_r2'])}</strong></td>"
                f"<td>{_fmt(m['linear_probe_mse'])}</td>"
                f"<td>{_fmt(m['effective_rank'], 2)}</td>"
                f"<td>{'COLLAPSED' if m['is_collapsed'] else 'OK'}</td>"
                "</tr>"
            )
        return "".join(rows)

    exp_a = lorenz_summary["experiment_a_numeric_seq_to_vision_cnn"]
    exp_b = lorenz_summary["experiment_b_numeric_vision_to_history_seq"]
    rows_a = _build_exp_table_rows(
        exp_a, ("untrained", "shuffled_null_ghost", "real_ghost_conv_3", "real_ghost_latent")
    )
    rows_b = _build_exp_table_rows(
        exp_b, ("untrained", "shuffled_null_ghost", "real_ghost_seq_2", "real_ghost_latent")
    )

    cross_records, _, has_pendulum = _extract_cross_world_records(lorenz_summary, pendulum_summary)
    cross_rows = "".join(
        "<tr>"
        f"<td><strong>{html.escape(r['label'].replace(chr(10), ' '))}</strong></td>"
        f"<td>{_fmt(r['untrained_ref'])}</td>"
        f"<td>{_fmt(r['null_ref'])}</td>"
        f"<td><strong>{_fmt(r['real_ref'])}</strong></td>"
        f"<td>{r['real_ref'] - r['null_ref']:+.4f}</td>"
        f"<td>{_fmt(r['untrained_r2'])} &rarr; <strong>{_fmt(r['real_r2'])}</strong></td>"
        "</tr>"
        for r in cross_records
    )

    export_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(str(item['entry_id']))}</code></td>"
        f"<td><code>{html.escape(str(item['weights_path']))}</code></td>"
        f"<td><code>{html.escape(str(item['json_path']))}</code></td>"
        f"<td>{'PASS' if item.get('roundtrip_ok') else 'FAIL'}</td>"
        "</tr>"
        for item in lorenz_summary.get("registry_exports", [])
    )

    fig_blocks: list[str] = []
    for fig_key, fig_path in figure_paths.items():
        b64 = _encode_png_base64(Path(fig_path))
        fig_blocks.append(
            "<section class='card'>"
            f"<h2>{html.escape(fig_key)}</h2>"
            f"<img src='data:image/png;base64,{b64}' alt='{html.escape(fig_key)}' />"
            "</section>"
        )

    pendulum_note = (
        "Pendulum exp03 summary loaded for 2-world comparison."
        if has_pendulum
        else "Pendulum exp03 summary not provided; displaying Lorenz standalone metrics."
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost M7B — Lorenz 3D Chaos &amp; Cross-World Genesis Dashboard</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 0;
      padding: 28px;
      line-height: 1.55;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{
      background: #0f172a;
      color: #f8fafc;
      padding: 24px 28px;
      border-radius: 12px;
      margin-bottom: 22px;
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 13.5px; }}
    .card {{
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 22px;
    }}
    .card h2 {{ margin-top: 0; font-size: 18px; color: #0f172a; }}
    .note {{ color: #475569; font-size: 13px; margin-bottom: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project Ghost M7B — Lorenz 3D Chaos Inverse Projection &amp; 2-World Genesis Dashboard</h1>
      <p>
        World: {html.escape(str(lorenz_summary['world_id']))} |
        Generated: {html.escape(str(lorenz_summary['created_at']))} |
        Split ({html.escape(str(split['sampling']))}):
        teacher_train={split['teacher_train']['n']} (seed={split['teacher_train']['seed']}),
        genesis={split['genesis']['n']} (seed={split['genesis']['seed']}),
        eval={split['eval']['n']} (seed={split['eval']['seed']}) |
        k={lorenz_summary['k']}, metric={html.escape(str(lorenz_summary['metric']))}, quick={lorenz_summary['quick']}
      </p>
    </header>

    <section class="card">
      <h2>1. Supervised Teacher Bodies (Trained Strictly on teacher_train_anchors)</h2>
      <table>
        <thead>
          <tr><th>Teacher Body</th><th>Modality</th><th>Holdout R&sup2;</th><th>Holdout MSE</th></tr>
        </thead>
        <tbody>{teacher_rows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>2. Experiment A: Numeric + HistorySeq(seq_2) &rarr; VisionCNN (Unseen eval_anchors)</h2>
      <p class="note">
        Teacher Ghost selected layers: <code>{html.escape(str(exp_a['teacher_ghost']['selected_layers']))}</code> |
        Edges: {int(exp_a['teacher_ghost']['n_edges'])} |
        Teacher Calibrated Alignment: {_fmt(exp_a['teacher_ghost']['calibrated_alignment_score'])}
      </p>
      <table>
        <thead>
          <tr>
            <th>Condition</th><th>Target Layer</th><th>ref_cal (&Delta; vs null)</th>
            <th>gt_cal</th><th>gt_f1</th><th>Probe R&sup2;</th><th>Probe MSE</th>
            <th>Eff. Rank</th><th>Health</th>
          </tr>
        </thead>
        <tbody>{rows_a}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>3. Experiment B: Numeric + VisionCNN &rarr; HistorySeq (Unseen eval_anchors)</h2>
      <p class="note">
        Teacher Ghost selected layers: <code>{html.escape(str(exp_b['teacher_ghost']['selected_layers']))}</code> |
        Edges: {int(exp_b['teacher_ghost']['n_edges'])} |
        Teacher Calibrated Alignment: {_fmt(exp_b['teacher_ghost']['calibrated_alignment_score'])}
      </p>
      <table>
        <thead>
          <tr>
            <th>Condition</th><th>Target Layer</th><th>ref_cal (&Delta; vs null)</th>
            <th>gt_cal</th><th>gt_f1</th><th>Probe R&sup2;</th><th>Probe MSE</th>
            <th>Eff. Rank</th><th>Health</th>
          </tr>
        </thead>
        <tbody>{rows_b}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>4. Cross-World Labelless Genesis Summary (Pendulum exp03 vs Lorenz exp04)</h2>
      <p class="note">{html.escape(pendulum_note)}</p>
      <table>
        <thead>
          <tr>
            <th>World / Body (Layer)</th><th>Untrained ref_cal</th><th>Shuffled Null ref_cal</th>
            <th>Real Ghost ref_cal</th><th>&Delta; vs Null</th><th>Probe R&sup2; (Untrained &rarr; Real)</th>
          </tr>
        </thead>
        <tbody>{cross_rows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>5. Exported Genesis Body Registry Artifacts</h2>
      <table>
        <thead>
          <tr><th>Entry ID</th><th>Weights Path</th><th>JSON Path</th><th>Round-Trip</th></tr>
        </thead>
        <tbody>{export_rows}</tbody>
      </table>
    </section>

    {"".join(fig_blocks)}
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
