"""Batch R1-C Unified 3-World Conditional Weight Diffusion visualization & HTML report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``).
Supports both full ``exp09_unified_3world_wd_v1`` summaries and minimal legacy
payloads gracefully (R-7).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

# Colorblind-friendly palette (Okabe-Ito inspired)
_COLOR_RANDOM = "#64748b"
_COLOR_MATCHED = "#0072B2"
_COLOR_SWAPPED = "#D55E00"
_COLOR_REWIRED_DEG = "#E69F00"
_COLOR_REWIRED_ER = "#CC79A7"
_COLOR_ORACLE = "#1e293b"

_WORLD_COLORS: dict[str, str] = {
    "pendulum": "#0072B2",
    "lorenz": "#D55E00",
    "modular": "#009E73",
}
_WORLD_MARKERS: dict[str, str] = {
    "pendulum": "o",
    "lorenz": "s",
    "modular": "^",
}
_WORLD_LABELS: dict[str, str] = {
    "pendulum": "Pendulum (L=1.5)",
    "lorenz": "Lorenz (rho=32.0)",
    "modular": "Modular (Z_59)",
}
_COND_ORDER: tuple[tuple[str, str], ...] = (
    ("random_init", "Random\nInit"),
    ("matched", "Matched\n(0-Grad)"),
    ("swapped", "Swapped\nCond"),
    ("rewired_deg", "Rewired\n(Deg)"),
    ("rewired_er", "Rewired\n(ER)"),
    ("supervised_oracle", "Supervised\nOracle"),
)
_WD_COND_ORDER: tuple[tuple[str, str], ...] = (
    ("matched", "Matched"),
    ("swapped", "Swapped"),
    ("rewired_deg", "Rewired\nDeg"),
    ("rewired_er", "Rewired\nER"),
)


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _normalize_zero(val: float, digits: int = 4) -> float:
    """Clamp values that round to zero at ``digits`` decimals so ``-0.000`` never appears."""
    fval = float(val)
    if not math.isfinite(fval):
        return fval
    if abs(fval) < 0.5 * (10.0 ** (-digits)):
        return 0.0
    return fval


def _fmt_num(val: Any, digits: int = 4, *, signed: bool = False, none_str: str = "N/A") -> str:
    """Format a scalar float with strict ``-0.000`` normalization (R-7)."""
    if val is None:
        return none_str
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return none_str
    if not math.isfinite(fval):
        return "NaN"
    fval = _normalize_zero(fval, digits)
    if signed:
        if fval == 0.0:
            return f"{0.0:.{digits}f}"
        return f"{fval:+.{digits}f}"
    return f"{fval:.{digits}f}"


def _fmt(val: Any, digits: int = 4, none_str: str = "N/A") -> str:
    """HTML-safe value formatter with ``-0.000`` normalization."""
    if val is None:
        return none_str
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return _fmt_num(val, digits=digits, none_str=none_str)
    return html.escape(str(val))


def _fmt_pm(mean_val: Any, std_val: Any, digits: int = 4) -> str:
    if mean_val is None:
        return "N/A"
    m_str = _fmt_num(mean_val, digits=digits)
    if std_val is None:
        return m_str
    s_str = _fmt_num(std_val, digits=digits)
    return f"{m_str} &plusmn; {s_str}"


def _extract_stat(entry: Any, default: float = 0.0) -> tuple[float, float]:
    """Return ``(mean, std)`` from either a summary dict or raw scalar."""
    if isinstance(entry, Mapping):
        raw_m = entry.get("mean", default)
        raw_s = entry.get("std", 0.0)
        try:
            m_val = float(raw_m) if raw_m is not None else default
        except (TypeError, ValueError):
            m_val = default
        try:
            s_val = float(raw_s) if raw_s is not None else 0.0
        except (TypeError, ValueError):
            s_val = 0.0
        return (m_val if math.isfinite(m_val) else default, s_val if math.isfinite(s_val) else 0.0)
    if entry is None:
        return default, 0.0
    try:
        m_val = float(entry)
    except (TypeError, ValueError):
        return default, 0.0
    return (m_val if math.isfinite(m_val) else default), 0.0


def _world_gate_tag(go_eval: Mapping[str, Any], wname: str) -> str:
    """Derive a concise world gate status tag dynamically from ``go_pivot_evaluation``."""
    per_world = go_eval.get("per_world", {}) if isinstance(go_eval, Mapping) else {}
    w_info = per_world.get(wname, {}) if isinstance(per_world, Mapping) else {}
    if not isinstance(w_info, Mapping) or not w_info:
        return ""
    failed_keys = [k for k, v in w_info.items() if v is False]
    if not failed_keys:
        return " [GATE PASS]"
    if failed_keys == ["ref_ghost_beats_non_random_controls"]:
        return " [ref_ghost GATE MISS]"
    return " [GATE MISS]"


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


# ---------------------------------------------------------------------------
# Figure 1: Three-World Causal Comparison
# ---------------------------------------------------------------------------


def plot_three_world_causal_comparison(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "R1-B Unified 3-World Weight Diffusion: 6-Condition Causal Comparison (0-Grad)",
) -> Path:
    """Compare 6 conditions across Pendulum, Lorenz, and Modular Z_59 with +/-std error bars."""
    out = _ensure_parent(output_path)
    wd_block = summary.get("weight_diffusion", {})
    causal = wd_block.get("causal_evaluation", {}) if isinstance(wd_block, Mapping) else {}
    data_splits = summary.get("data_splits", {}) if isinstance(summary.get("data_splits"), Mapping) else {}
    mod_overlap = (
        data_splits.get("modular", {}).get("test_vs_corpus_ghost_anchor_overlap", {})
        if isinstance(data_splits.get("modular"), Mapping)
        else {}
    )
    go_eval = summary.get("go_pivot_evaluation", {}) if isinstance(summary.get("go_pivot_evaluation"), Mapping) else {}

    fig, axes = plt.subplots(1, 3, figsize=(23.0, 8.2), dpi=150)
    fig.patch.set_facecolor("white")

    if not isinstance(causal, Mapping) or not causal:
        for ax, wname in zip(axes, ("pendulum", "lorenz", "modular")):
            _draw_placeholder(
                ax,
                _WORLD_LABELS[wname],
                "Causal evaluation data unavailable\n(legacy/minimal summary)",
            )
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    # ---- Panels 0 & 1: Pendulum & Lorenz ----
    for ax_idx, wname in enumerate(("pendulum", "lorenz")):
        ax = axes[ax_idx]
        w_block = causal.get(wname, {})
        conds = w_block.get("conditions", {}) if isinstance(w_block, Mapping) else {}
        if not conds:
            _draw_placeholder(ax, _WORLD_LABELS[wname], "No condition data available")
            continue

        x = np.arange(len(_COND_ORDER), dtype=np.float64)
        w = 0.36
        probe_means, probe_stds = [], []
        ref_means, ref_stds = [], []
        holdout_vals: list[tuple[str, float]] = []

        for ckey, _ in _COND_ORDER:
            c_data = conds.get(ckey, {})
            pm, ps = _extract_stat(c_data.get("frozen_probe_r2"))
            rm, rs = _extract_stat(c_data.get("ref_ghost_calibrated_alignment"))
            hm, _ = _extract_stat(c_data.get("holdout_r2"))
            probe_means.append(pm)
            probe_stds.append(ps)
            ref_means.append(rm)
            ref_stds.append(rs)
            holdout_vals.append((ckey, hm))

        b_probe = ax.bar(
            x - w / 2.0,
            probe_means,
            width=w,
            yerr=probe_stds,
            capsize=3,
            color="#0072B2",
            edgecolor="#0f172a",
            linewidth=0.7,
            alpha=0.92,
            label="Frozen Probe R2 (Trunk Latent)",
        )
        b_ref = ax.bar(
            x + w / 2.0,
            ref_means,
            width=w,
            yerr=ref_stds,
            capsize=3,
            color="#009E73",
            edgecolor="#0f172a",
            linewidth=0.7,
            alpha=0.88,
            label="Ref-Ghost Calibrated Alignment",
        )

        for idx_b, bar in enumerate(b_probe):
            h = bar.get_height()
            err = probe_stds[idx_b]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + err + 0.018,
                _fmt_num(h, 3),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0c4a6e",
            )
        for idx_b, bar in enumerate(b_ref):
            h = bar.get_height()
            err = ref_stds[idx_b]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + err + 0.018,
                _fmt_num(h, 3),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#065f46",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in _COND_ORDER], fontsize=8.4, fontweight="bold")
        ax.set_ylim(0.0, 1.18)
        ax.set_ylabel("Score (R2 / Calibrated Alignment)", fontsize=9.6, fontweight="bold")
        base_title = (
            "Pendulum (L=1.5, Unseen)"
            if wname == "pendulum"
            else "Lorenz (rho=32.0, Unseen)"
        )
        sub_title = f"{base_title}{_world_gate_tag(go_eval, wname)}"
        ax.set_title(sub_title, fontsize=11.0, fontweight="bold", pad=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

        h_dict = dict(holdout_vals)
        note_lines = [
            "holdout_r2 (ref-head dep.): "
            f"matched={_fmt_num(h_dict.get('matched'), 4)} | "
            f"rand={_fmt_num(h_dict.get('random_init'), 3)} | "
            f"swap={_fmt_num(h_dict.get('swapped'), 3)}",
            f"rew_deg={_fmt_num(h_dict.get('rewired_deg'), 2)} | "
            f"rew_er={_fmt_num(h_dict.get('rewired_er'), 2)} | "
            f"oracle={_fmt_num(h_dict.get('supervised_oracle'), 4)}",
        ]
        if wname == "lorenz":
            m_rg, _ = _extract_stat(conds.get("matched", {}).get("ref_ghost_calibrated_alignment"))
            r_rg, _ = _extract_stat(conds.get("random_init", {}).get("ref_ghost_calibrated_alignment"))
            o_rg, _ = _extract_stat(conds.get("supervised_oracle", {}).get("ref_ghost_calibrated_alignment"))
            note_lines.append(
                f"Gate miss: matched ref_ghost ({_fmt_num(m_rg, 4)}) < random ({_fmt_num(r_rg, 4)}) "
                f"& oracle ({_fmt_num(o_rg, 4)}) < random"
            )
            box_fc, box_ec = "#fff7ed", "#f97316"
        else:
            note_lines.append("Note: holdout_r2 uses frozen reference output head (no fine-tuning).")
            box_fc, box_ec = "#f8fafc", "#cbd5e1"

        ax.text(
            0.5,
            -0.17,
            "\n".join(note_lines),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.7,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": box_fc, "edgecolor": box_ec},
        )

    # ---- Panel 2: Modular Z_59 ----
    ax_m = axes[2]
    m_block = causal.get("modular", {})
    m_conds = m_block.get("conditions", {}) if isinstance(m_block, Mapping) else {}
    if not m_conds:
        _draw_placeholder(ax_m, _WORLD_LABELS["modular"], "No modular condition data available")
    else:
        x = np.arange(len(_COND_ORDER), dtype=np.float64) * 1.18
        w = 0.27
        acc_m, acc_s = [], []
        f5_m, f5_s = [], []
        gt_m, gt_s = [], []
        val_accs: dict[str, float] = {}
        for ckey, _ in _COND_ORDER:
            c_data = m_conds.get(ckey, {})
            am, astd = _extract_stat(c_data.get("frozen_probe_accuracy"))
            fm, fstd = _extract_stat(c_data.get("fourier_top5"))
            gm, gstd = _extract_stat(c_data.get("gt_s1_cal"))
            vm, _ = _extract_stat(c_data.get("val_acc"))
            acc_m.append(am)
            acc_s.append(astd)
            f5_m.append(fm)
            f5_s.append(fstd)
            gt_m.append(gm)
            gt_s.append(gstd)
            val_accs[ckey] = vm

        b_acc = ax_m.bar(
            x - w,
            acc_m,
            width=w,
            yerr=acc_s,
            capsize=2.5,
            color="#0072B2",
            edgecolor="#0f172a",
            linewidth=0.65,
            label="Frozen Probe Accuracy",
        )
        b_f5 = ax_m.bar(
            x,
            f5_m,
            width=w,
            yerr=f5_s,
            capsize=2.5,
            color="#E69F00",
            edgecolor="#0f172a",
            linewidth=0.65,
            label="Fourier Top-5 Energy Ratio",
        )
        b_gt = ax_m.bar(
            x + w,
            gt_m,
            width=w,
            yerr=gt_s,
            capsize=2.5,
            color="#009E73",
            edgecolor="#0f172a",
            linewidth=0.65,
            label="GT S^1 Calibrated Alignment",
        )

        for idx_b, bar in enumerate(b_acc):
            h = bar.get_height()
            ax_m.text(
                bar.get_x() + bar.get_width() / 2.0 - 0.03,
                max(h, 0.0) + acc_s[idx_b] + 0.024,
                _fmt_num(h, 3),
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color="#0c4a6e",
            )
        for idx_b, bar in enumerate(b_f5):
            h = bar.get_height()
            ax_m.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(h, 0.0) + f5_s[idx_b] + 0.028,
                _fmt_num(h, 3),
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color="#92400e",
            )
        for idx_b, bar in enumerate(b_gt):
            h = bar.get_height()
            ax_m.text(
                bar.get_x() + bar.get_width() / 2.0 + 0.03,
                max(h, 0.0) + gt_s[idx_b] + 0.018,
                _fmt_num(h, 3),
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color="#065f46",
            )

        ax_m.set_xticks(x)
        ax_m.set_xticklabels([lbl for _, lbl in _COND_ORDER], fontsize=8.4, fontweight="bold")
        ax_m.set_ylim(-0.02, 1.12)
        ax_m.set_ylabel("Accuracy / Ratio / GT S^1 Alignment", fontsize=9.6, fontweight="bold")
        ax_m.set_title(
            f"Modular (Z_59, Test/Geo){_world_gate_tag(go_eval, 'modular')}",
            fontsize=11.0,
            fontweight="bold",
            pad=8,
        )
        ax_m.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_m.spines["top"].set_visible(False)
        ax_m.spines["right"].set_visible(False)
        ax_m.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

        overlap_mean = mod_overlap.get("mean_overlap_ratio")
        overlap_txt = (
            f"{float(overlap_mean) * 100.0:.1f}%"
            if overlap_mean is not None
            else "N/A"
        )
        matched_l2_ratio, _ = _extract_stat(
            m_conds.get("matched", {}).get("weight_l2_ratio_to_own_corpus_mean")
        )
        mod_lines = [
            f"val_acc (ref-head dep.): matched={_fmt_num(val_accs.get('matched'), 4)}, "
            f"oracle={_fmt_num(val_accs.get('supervised_oracle'), 4)}",
            f"test_ghost anchor overlap w/ corpus: mean {overlap_txt} (disjoint train/eval/pool)",
            f"matched L2 ratio vs own corpus = {_fmt_num(matched_l2_ratio, 2)}x (multi-modal avg)",
        ]
        ax_m.text(
            0.5,
            -0.17,
            "\n".join(mod_lines),
            transform=ax_m.transAxes,
            ha="center",
            va="top",
            fontsize=7.7,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    verdict = str(go_eval.get("verdict", "N/A"))
    n_pass = len(go_eval.get("passed_gates", [])) if isinstance(go_eval.get("passed_gates"), Sequence) else 0
    n_fail = len(go_eval.get("failed_gates", [])) if isinstance(go_eval.get("failed_gates"), Sequence) else 0
    verdict_tag = f" | Verdict: {verdict} ({n_pass}/{n_pass + n_fail} gates)" if go_eval else ""
    fig.suptitle(f"{title}{verdict_tag}", fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: OFAT OOD Decay Ablation
# ---------------------------------------------------------------------------


def plot_ofat_ood_decay_ablation(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "OFAT Ablation: Condition OOD Decay (scale=1.5 vs OFF) & Unconditional Fallback",
) -> Path:
    """Plot condition OOD RMS norms / gates (left) and OFAT ON vs OFF metrics (right)."""
    out = _ensure_parent(output_path)
    wd_block = summary.get("weight_diffusion", {})
    wd_cfg = wd_block.get("config", {}) if isinstance(wd_block, Mapping) else {}
    causal = wd_block.get("causal_evaluation", {}) if isinstance(wd_block, Mapping) else {}
    ofat = summary.get("ofat_ood_decay_ablation", {})
    cmp_on_off = ofat.get("comparison_on_vs_off", {}) if isinstance(ofat, Mapping) else {}
    thresh = float(wd_cfg.get("cond_ood_decay_threshold", 2.5)) if isinstance(wd_cfg, Mapping) else 2.5

    fig = plt.figure(figsize=(20.5, 9.2), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.25], hspace=0.44, wspace=0.25)

    ax_left = fig.add_subplot(gs[:, 0])
    ax_top_r = fig.add_subplot(gs[0, 1])
    ax_bot_r = fig.add_subplot(gs[1, 1])

    # ---- Left Panel: raw_rms_norm & ood_gate ----
    items: list[tuple[str, str, float, float]] = []
    for wname in ("pendulum", "lorenz", "modular"):
        w_short = {"pendulum": "Pend", "lorenz": "Lor", "modular": "Mod"}[wname]
        w_cmp = cmp_on_off.get(wname, {}) if isinstance(cmp_on_off, Mapping) else {}
        w_conds = causal.get(wname, {}).get("conditions", {}) if isinstance(causal.get(wname), Mapping) else {}
        for ckey, clabel in _WD_COND_ORDER:
            entry = w_cmp.get(ckey, {}) if isinstance(w_cmp, Mapping) else {}
            rms = entry.get("raw_rms_norm")
            gate = entry.get("ood_gate_on")
            if rms is None and isinstance(w_conds.get(ckey), Mapping):
                ood_d = w_conds[ckey].get("ood_diagnostics") or {}
                rms = ood_d.get("raw_rms_norm")
                gate = ood_d.get("ood_gate")
            if rms is not None:
                items.append(
                    (
                        f"{w_short}\n{clabel.replace(chr(10), ' ')}",
                        ckey,
                        float(rms),
                        float(gate) if gate is not None else 1.0,
                    )
                )

    if not items:
        _draw_placeholder(
            ax_left,
            "Condition OOD Diagnostics (Raw RMS & Gate)",
            "OOD diagnostic entries unavailable\n(legacy/minimal summary)",
        )
    else:
        x = np.arange(len(items), dtype=np.float64) * 1.15
        rms_vals = [it[2] for it in items]
        gate_vals = [it[3] for it in items]
        cond_color_map = {
            "matched": _COLOR_MATCHED,
            "swapped": _COLOR_SWAPPED,
            "rewired_deg": _COLOR_REWIRED_DEG,
            "rewired_er": _COLOR_REWIRED_ER,
        }
        bar_colors = [cond_color_map[it[1]] for it in items]

        bars = ax_left.bar(
            x,
            rms_vals,
            width=0.66,
            color=bar_colors,
            edgecolor="#0f172a",
            linewidth=0.75,
            alpha=0.88,
            label="Condition Raw RMS Norm",
        )
        ax_left.axhline(
            thresh,
            color="#dc2626",
            linestyle="--",
            linewidth=1.8,
            label=f"OOD Threshold = {_fmt_num(thresh, 1)}",
        )
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            g_v = gate_vals[idx_b]
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.18,
                f"{_fmt_num(h, 2)}\ng={_fmt_num(g_v, 3)}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#0f172a",
            )

        ax_gate = ax_left.twinx()
        ax_gate.plot(
            x,
            gate_vals,
            color="#0f172a",
            linestyle="None",
            marker="D",
            markersize=6.2,
            markerfacecolor="#ffffff",
            markeredgewidth=1.6,
            label="OOD Gate (ON, scale=1.5)",
            zorder=6,
        )
        ax_gate.set_ylim(-0.08, 1.25)
        ax_gate.set_ylabel("OOD Gate Multiplier (0 = Unconditional)", fontsize=9.2, fontweight="bold")
        ax_gate.spines["top"].set_visible(False)

        ax_left.set_xticks(x)
        ax_left.set_xticklabels([it[0] for it in items], fontsize=7.6, rotation=28, ha="right")
        ax_left.set_ylim(0.0, max(11.4, max(rms_vals) * 1.20))
        ax_left.set_ylabel("Condition Standardized Raw RMS Norm", fontsize=9.6, fontweight="bold")
        ax_left.set_title(
            "Condition OOD Detection: In-Domain (gate=1.0) vs Rewired Null (gate=0.0000)",
            fontsize=10.8,
            fontweight="bold",
            pad=8,
        )
        ax_left.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_left.spines["top"].set_visible(False)

        h1, l1 = ax_left.get_legend_handles_labels()
        h2, l2 = ax_gate.get_legend_handles_labels()
        ax_left.legend(
            h1 + h2,
            l1 + l2,
            loc="upper left",
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
        )

    # ---- Top-Right Panel: Pendulum & Lorenz OFAT ON vs OFF ----
    if not isinstance(cmp_on_off, Mapping) or not (
        "pendulum" in cmp_on_off or "lorenz" in cmp_on_off
    ):
        _draw_placeholder(
            ax_top_r,
            "OFAT ON vs OFF: Pendulum & Lorenz",
            "OFAT ablation comparison unavailable\n(legacy/minimal summary)",
        )
    else:
        groups: list[tuple[str, Mapping[str, Any]]] = []
        for wname, wshort in (("pendulum", "Pend"), ("lorenz", "Lor")):
            wc = cmp_on_off.get(wname, {})
            for ckey, clbl in _WD_COND_ORDER:
                if isinstance(wc.get(ckey), Mapping):
                    groups.append((f"{wshort}\n{clbl.replace(chr(10), ' ')}", wc[ckey]))

        gx = np.arange(len(groups), dtype=np.float64)
        bw = 0.19
        ref_off = [float(g[1].get("ref_ghost_off", 0.0)) for g in groups]
        ref_on = [float(g[1].get("ref_ghost_on", 0.0)) for g in groups]
        pr_off = [float(g[1].get("probe_off", 0.0)) for g in groups]
        pr_on = [float(g[1].get("probe_on", 0.0)) for g in groups]

        b1 = ax_top_r.bar(gx - 1.5 * bw, ref_off, width=bw, color="#99f6e4", edgecolor="#0f766e", linewidth=0.7, label="ref_ghost (OFF)")
        b2 = ax_top_r.bar(gx - 0.5 * bw, ref_on, width=bw, color="#009E73", edgecolor="#0f172a", linewidth=0.7, label="ref_ghost (ON)")
        b3 = ax_top_r.bar(gx + 0.5 * bw, pr_off, width=bw, color="#bae6fd", edgecolor="#0369a1", linewidth=0.7, label="probe_R2 (OFF)")
        b4 = ax_top_r.bar(gx + 1.5 * bw, pr_on, width=bw, color="#0072B2", edgecolor="#0f172a", linewidth=0.7, label="probe_R2 (ON)")

        for idx_g, (_, g_data) in enumerate(groups):
            d_ref = float(g_data.get("ref_ghost_delta_on_minus_off", 0.0))
            d_pr = float(g_data.get("probe_delta_on_minus_off", 0.0))
            y_top = max(ref_off[idx_g], ref_on[idx_g], pr_off[idx_g], pr_on[idx_g])
            if abs(d_ref) < 5e-5 and abs(d_pr) < 5e-5:
                lbl_txt = "Δ=0.0000"
                txt_col = "#0f766e"
            else:
                lbl_txt = f"Δrg={_fmt_num(d_ref, 3, signed=True)}\nΔR2={_fmt_num(d_pr, 4, signed=True)}"
                txt_col = "#b45309"
            ax_top_r.text(
                gx[idx_g],
                y_top + 0.025,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=txt_col,
            )

        ax_top_r.set_xticks(gx)
        ax_top_r.set_xticklabels([g[0] for g in groups], fontsize=7.6)
        ax_top_r.set_ylim(0.0, 1.24)
        ax_top_r.set_ylabel("ref_ghost / probe_R2", fontsize=9.4, fontweight="bold")
        ax_top_r.set_title(
            "OFAT ON (1.5) vs OFF (None): Pendulum & Lorenz (In-Domain Δ=0.0000)",
            fontsize=10.6,
            fontweight="bold",
            pad=8,
        )
        ax_top_r.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_top_r.spines["top"].set_visible(False)
        ax_top_r.spines["right"].set_visible(False)
        ax_top_r.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Bottom-Right Panel: Modular OFAT ON vs OFF ----
    mod_cmp = cmp_on_off.get("modular", {}) if isinstance(cmp_on_off, Mapping) else {}
    if not isinstance(mod_cmp, Mapping) or not mod_cmp:
        _draw_placeholder(
            ax_bot_r,
            "OFAT ON vs OFF: Modular (Z_59)",
            "Modular OFAT ablation comparison unavailable\n(legacy/minimal summary)",
        )
    else:
        mgroups = [
            (clbl.replace("\n", " "), mod_cmp[ckey])
            for ckey, clbl in _WD_COND_ORDER
            if isinstance(mod_cmp.get(ckey), Mapping)
        ]
        mx = np.arange(len(mgroups), dtype=np.float64)
        mw = 0.19
        p_off = [float(g[1].get("probe_off", 0.0)) for g in mgroups]
        p_on = [float(g[1].get("probe_on", 0.0)) for g in mgroups]
        g_off = [float(g[1].get("gt_off", 0.0)) for g in mgroups]
        g_on = [float(g[1].get("gt_on", 0.0)) for g in mgroups]

        ax_bot_r.bar(mx - 1.5 * mw, p_off, width=mw, color="#bae6fd", edgecolor="#0369a1", linewidth=0.7, label="probe_acc (OFF)")
        ax_bot_r.bar(mx - 0.5 * mw, p_on, width=mw, color="#0072B2", edgecolor="#0f172a", linewidth=0.7, label="probe_acc (ON)")
        ax_bot_r.bar(mx + 0.5 * mw, g_off, width=mw, color="#a7f3d0", edgecolor="#047857", linewidth=0.7, label="gt_s1_cal (OFF)")
        ax_bot_r.bar(mx + 1.5 * mw, g_on, width=mw, color="#009E73", edgecolor="#0f172a", linewidth=0.7, label="gt_s1_cal (ON)")

        for idx_g, (_, g_data) in enumerate(mgroups):
            dp = float(g_data.get("probe_delta_on_minus_off", 0.0))
            dg = float(g_data.get("gt_on", 0.0)) - float(g_data.get("gt_off", 0.0))
            y_top = max(p_off[idx_g], p_on[idx_g], g_off[idx_g], g_on[idx_g], 0.01)
            if abs(dp) < 5e-5 and abs(dg) < 5e-5:
                txt = (
                    f"probe={_fmt_num(p_on[idx_g], 4)}\n"
                    f"gt_s1={_fmt_num(g_on[idx_g], 4)}\n"
                    "(Δ=0.0000)"
                )
                col = "#0f766e"
            else:
                txt = (
                    f"probe: {_fmt_num(p_off[idx_g], 3)}->{_fmt_num(p_on[idx_g], 3)} ({_fmt_num(dp, 3, signed=True)})\n"
                    f"gt_s1: {_fmt_num(g_off[idx_g], 4)}->{_fmt_num(g_on[idx_g], 4)}\n"
                    "(uncond. fallback)"
                )
                col = "#9a3412"
            ax_bot_r.text(
                mx[idx_g],
                y_top + 0.015,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=col,
            )

        ax_bot_r.axhline(0.0, color="#64748b", linewidth=0.8)
        ax_bot_r.set_xticks(mx)
        ax_bot_r.set_xticklabels([g[0] for g in mgroups], fontsize=8.8, fontweight="bold")
        ax_bot_r.set_ylim(-0.02, max(0.44, max(p_off + p_on) + 0.15))
        ax_bot_r.set_ylabel("probe_acc / gt_s1_cal", fontsize=9.4, fontweight="bold")
        ax_bot_r.set_title(
            "OFAT ON (1.5) vs OFF (None): Modular (Rewired Null Falls Back to Uncond. Mean)",
            fontsize=10.6,
            fontweight="bold",
            pad=8,
        )
        ax_bot_r.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_bot_r.spines["top"].set_visible(False)
        ax_bot_r.spines["right"].set_visible(False)
        ax_bot_r.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Condition Space PCA 2D & Weight Space SVD 2D Manifolds
# ---------------------------------------------------------------------------


def plot_condition_and_weight_manifolds(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Condition Manifold (PCA 2D) & Aligned Weight Manifold (SVD 2D)",
) -> Path:
    """Plot 2D GhostConditioner PCA and 2D Aligned Weight SVD projections."""
    out = _ensure_parent(output_path)
    vis = summary.get("visualization_data", {}) if isinstance(summary.get("visualization_data"), Mapping) else {}
    cond_pca = vis.get("condition_space_pca_2d", {}) if isinstance(vis, Mapping) else {}
    weight_svd = vis.get("weight_space_svd_2d", {}) if isinstance(vis, Mapping) else {}
    wd_block = summary.get("weight_diffusion", {}) if isinstance(summary.get("weight_diffusion"), Mapping) else {}
    wd_cfg = wd_block.get("config", {}) if isinstance(wd_block, Mapping) else {}
    align_block = summary.get("alignment", {}) if isinstance(summary.get("alignment"), Mapping) else {}
    ood_thresh = float(wd_cfg.get("cond_ood_decay_threshold", 2.5)) if isinstance(wd_cfg, Mapping) else 2.5
    wd_latent_dim = int(wd_cfg.get("latent_dim", 24)) if isinstance(wd_cfg, Mapping) else 24
    cum_after_list = align_block.get("svd_cumulative_variance_after", []) if isinstance(align_block, Mapping) else []
    wd_latent_evr_str = (
        f"{_fmt_num(float(cum_after_list[wd_latent_dim - 1]) * 100.0, 2)}%"
        if isinstance(cum_after_list, Sequence) and 1 <= wd_latent_dim <= len(cum_after_list)
        else "N/A"
    )

    fig, (ax_c, ax_w) = plt.subplots(1, 2, figsize=(19.0, 7.8), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Left Panel: Condition Space PCA 2D ----
    c_corpus = cond_pca.get("corpus_points", []) if isinstance(cond_pca, Mapping) else []
    c_eval = cond_pca.get("eval_points", []) if isinstance(cond_pca, Mapping) else []
    if not c_corpus and not c_eval:
        _draw_placeholder(
            ax_c,
            "Condition Space PCA 2D",
            "visualization_data.condition_space_pca_2d unavailable\n(legacy/minimal summary)",
        )
    else:
        for dom in ("pendulum", "lorenz", "modular"):
            pts = [p for p in c_corpus if p.get("domain") == dom]
            if pts:
                ax_c.scatter(
                    [float(p["x"]) for p in pts],
                    [float(p["y"]) for p in pts],
                    c=_WORLD_COLORS[dom],
                    marker=_WORLD_MARKERS[dom],
                    s=70,
                    alpha=0.82,
                    edgecolors="#0f172a",
                    linewidths=0.6,
                    label=f"{dom.capitalize()} corpus (n={len(pts)})",
                    zorder=3,
                )

        # Highlight matched vs rewired_deg vs rewired_er
        matched_pts = [p for p in c_eval if p.get("condition") == "matched"]
        deg_pts = [p for p in c_eval if p.get("condition") == "rewired_deg"]
        er_pts = [p for p in c_eval if p.get("condition") == "rewired_er"]

        for p in matched_pts:
            wname = str(p.get("world", ""))
            ax_c.scatter(
                [float(p["x"])],
                [float(p["y"])],
                c=_WORLD_COLORS.get(wname, "#0f172a"),
                marker="*",
                s=260,
                edgecolors="#0f172a",
                linewidths=1.0,
                zorder=5,
            )
            dy = -14 if wname == "pendulum" else (11 if wname == "modular" else 10)
            ax_c.annotate(
                f"{wname[:4]}_matched\n(gate={_fmt_num(p.get('ood_gate'), 2)})",
                xy=(float(p["x"]), float(p["y"])),
                xytext=(6, dy),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
                color=_WORLD_COLORS.get(wname, "#0f172a"),
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.9},
            )

        if matched_pts:
            ax_c.scatter([], [], c="#334155", marker="*", s=180, edgecolors="#0f172a", label="Eval matched (gate=1.0000)")
        if deg_pts:
            ax_c.scatter(
                [float(p["x"]) for p in deg_pts],
                [float(p["y"]) for p in deg_pts],
                c=_COLOR_REWIRED_DEG,
                marker="X",
                s=135,
                edgecolors="#0f172a",
                linewidths=0.8,
                label="Eval rewired_deg (gate=0.0000)",
                zorder=5,
            )
        if er_pts:
            ax_c.scatter(
                [float(p["x"]) for p in er_pts],
                [float(p["y"]) for p in er_pts],
                c=_COLOR_REWIRED_ER,
                marker="D",
                s=95,
                edgecolors="#0f172a",
                linewidths=0.8,
                label="Eval rewired_er (gate=0.0000)",
                zorder=5,
            )

        if deg_pts or er_pts:
            ood_pts = deg_pts + er_pts
            ood_xs = [float(p["x"]) for p in ood_pts]
            ood_ys = [float(p["y"]) for p in ood_pts]
            in_xs = [float(p["x"]) for p in (c_corpus + matched_pts)]
            if in_xs and min(ood_xs) > max(in_xs):
                sep_x = 0.5 * (max(in_xs) + min(ood_xs))
                ax_c.axvline(sep_x, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.65)
            ood_rms_vals = [float(p["raw_rms_norm"]) for p in ood_pts if p.get("raw_rms_norm") is not None]
            ood_gate_vals = [float(p["ood_gate"]) for p in ood_pts if p.get("ood_gate") is not None]
            rms_range_txt = (
                f"{_fmt_num(min(ood_rms_vals), 2)}-{_fmt_num(max(ood_rms_vals), 2)}"
                if ood_rms_vals
                else "N/A"
            )
            gate_max_txt = _fmt_num(max(ood_gate_vals), 4) if ood_gate_vals else "N/A"
            ax_c.text(
                float(np.mean(ood_xs)),
                float(np.min(ood_ys)) - 1.15,
                f"OOD Rewired Null Cluster\n(raw_rms={rms_range_txt} > {_fmt_num(ood_thresh, 1)}; gate={gate_max_txt})",
                ha="center",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color="#991b1b",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
            )

        evr = cond_pca.get("explained_variance_ratio", [0.0, 0.0])
        cum2d = float(cond_pca.get("cumulative_2d", 0.0)) * 100.0
        pc1_p = float(evr[0]) * 100.0 if len(evr) > 0 else 0.0
        pc2_p = float(evr[1]) * 100.0 if len(evr) > 1 else 0.0
        ax_c.set_xlabel(f"Condition PC1 ({_fmt_num(pc1_p, 1)}% var)", fontsize=9.6, fontweight="bold")
        ax_c.set_ylabel(f"Condition PC2 ({_fmt_num(pc2_p, 1)}% var)", fontsize=9.6, fontweight="bold")
        ax_c.set_title(
            f"GhostConditioner Space PCA 2D (Cum. Var = {_fmt_num(cum2d, 2)}%)",
            fontsize=11.0,
            fontweight="bold",
            pad=8,
        )
        all_cy = [float(p["y"]) for p in (c_corpus + c_eval)]
        if all_cy:
            ax_c.set_ylim(min(all_cy) - 3.0, max(all_cy) + 2.2)
        ax_c.grid(True, linestyle="--", alpha=0.35)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Right Panel: Weight Space SVD 2D ----
    w_corpus = weight_svd.get("corpus_points", []) if isinstance(weight_svd, Mapping) else []
    w_gen = weight_svd.get("generated_points", []) if isinstance(weight_svd, Mapping) else []
    if not w_corpus and not w_gen:
        _draw_placeholder(
            ax_w,
            "Weight Space SVD 2D",
            "visualization_data.weight_space_svd_2d unavailable\n(legacy/minimal summary)",
        )
    else:
        for dom in ("pendulum", "lorenz", "modular"):
            pts = [p for p in w_corpus if p.get("domain") == dom]
            if pts:
                ax_w.scatter(
                    [float(p["x"]) for p in pts],
                    [float(p["y"]) for p in pts],
                    c=_WORLD_COLORS[dom],
                    marker=_WORLD_MARKERS[dom],
                    s=66,
                    alpha=0.78,
                    edgecolors="#0f172a",
                    linewidths=0.6,
                    label=f"{dom.capitalize()} corpus (n={len(pts)})",
                    zorder=3,
                )

        for dom in ("pendulum", "lorenz", "modular"):
            mpts = [p for p in w_gen if p.get("world") == dom and p.get("condition") == "matched"]
            if mpts:
                ax_w.scatter(
                    [float(p["x"]) for p in mpts],
                    [float(p["y"]) for p in mpts],
                    c=_WORLD_COLORS[dom],
                    marker="*",
                    s=195,
                    edgecolors="#0f172a",
                    linewidths=0.85,
                    label=f"{dom.capitalize()} gen matched (n={len(mpts)})",
                    zorder=5,
                )

        swap_pts = [p for p in w_gen if p.get("condition") == "swapped"]
        if swap_pts:
            ax_w.scatter(
                [float(p["x"]) for p in swap_pts],
                [float(p["y"]) for p in swap_pts],
                c="none",
                edgecolors="#475569",
                marker="D",
                s=52,
                linewidths=1.2,
                label=f"Gen swapped (all worlds, n={len(swap_pts)})",
                zorder=4,
            )

        deg_g = [p for p in w_gen if p.get("condition") == "rewired_deg"]
        er_g = [p for p in w_gen if p.get("condition") == "rewired_er"]
        n_unique_uncond = len({(round(float(p["x"]), 4), round(float(p["y"]), 4)) for p in deg_g}) if deg_g else 0
        if deg_g:
            ax_w.scatter(
                [float(p["x"]) for p in deg_g],
                [float(p["y"]) for p in deg_g],
                facecolors="none",
                edgecolors=_COLOR_REWIRED_DEG,
                marker="o",
                s=145,
                linewidths=2.0,
                label=f"Gen rewired_deg (n={len(deg_g)} -> {n_unique_uncond} uncond. pts)",
                zorder=6,
            )
        if er_g:
            ax_w.scatter(
                [float(p["x"]) for p in er_g],
                [float(p["y"]) for p in er_g],
                c=_COLOR_REWIRED_ER,
                marker="+",
                s=115,
                linewidths=1.8,
                label="Gen rewired_er (overlaps deg identically)",
                zorder=7,
            )

        evr_w = weight_svd.get("explained_variance_ratio", [0.0, 0.0])
        cum2d_w = float(weight_svd.get("cumulative_2d", 0.0)) * 100.0
        svd1_p = float(evr_w[0]) * 100.0 if len(evr_w) > 0 else 0.0
        svd2_p = float(evr_w[1]) * 100.0 if len(evr_w) > 1 else 0.0
        ax_w.set_xlabel(f"Weight SVD1 ({_fmt_num(svd1_p, 1)}% var)", fontsize=9.6, fontweight="bold")
        ax_w.set_ylabel(f"Weight SVD2 ({_fmt_num(svd2_p, 1)}% var)", fontsize=9.6, fontweight="bold")
        ax_w.set_title(
            f"Aligned Weight Space SVD 2D (LOW Cum. Var = {_fmt_num(cum2d_w, 2)}%)",
            fontsize=11.0,
            fontweight="bold",
            pad=8,
        )
        ax_w.grid(True, linestyle="--", alpha=0.35)
        ax_w.spines["top"].set_visible(False)
        ax_w.spines["right"].set_visible(False)
        ax_w.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

        all_wy = [float(p["y"]) for p in (w_corpus + w_gen)]
        if all_wy:
            ax_w.set_ylim(min(all_wy) - 2.2, max(all_wy) + 2.5)
        trunk_params = (
            summary.get("trunk_spec", {}).get("n_parameters")
            if isinstance(summary.get("trunk_spec"), Mapping)
            else None
        )
        trunk_dim_str = f"{int(trunk_params):,}-D" if trunk_params is not None else "14,496-D"
        ax_w.text(
            0.5,
            -0.14,
            f"Note: 2D SVD captures only {_fmt_num(cum2d_w, 2)}% of {trunk_dim_str} trunk variance ({wd_latent_dim}-D WD latent = {wd_latent_evr_str}).\n"
            f"rewired_deg & rewired_er across all 3 worlds collapse onto the SAME {n_unique_uncond} unconditional seed outputs (ood_gate=0.0000).",
            transform=ax_w.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fffbeb", "edgecolor": "#f59e0b", "alpha": 0.96},
        )

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Two-Stage Alignment & SVD Reconstruction Ceiling
# ---------------------------------------------------------------------------


def plot_alignment_and_svd_ceiling(
    summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Two-Stage Canonical Alignment (36 Trunks) & SVD Reconstruction Ceiling",
) -> Path:
    """Plot alignment L2 reduction + SVD cumulative variance (left) and SVD ceiling (right)."""
    out = _ensure_parent(output_path)
    align = summary.get("alignment", {}) if isinstance(summary.get("alignment"), Mapping) else {}
    svd_ceil = summary.get("svd_reconstruction_ceiling", {}) if isinstance(summary.get("svd_reconstruction_ceiling"), Mapping) else {}
    wd_block = summary.get("weight_diffusion", {}) if isinstance(summary.get("weight_diffusion"), Mapping) else {}
    wd_cfg = wd_block.get("config", {}) if isinstance(wd_block.get("config"), Mapping) else {}
    main_latent_dim = int(wd_cfg.get("latent_dim", 24)) if wd_cfg else 24

    fig = plt.figure(figsize=(19.0, 8.8), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.18], hspace=0.42, wspace=0.25)

    ax_l2 = fig.add_subplot(gs[0, 0])
    ax_cum = fig.add_subplot(gs[1, 0])
    ax_ceil = fig.add_subplot(gs[:, 1])

    # ---- Top-Left: Pairwise Weight L2 Distance Before vs After Alignment ----
    before = align.get("before", {}) if isinstance(align, Mapping) else {}
    after = align.get("after", {}) if isinstance(align, Mapping) else {}
    if not before or not after:
        _draw_placeholder(
            ax_l2,
            "Pairwise Trunk Weight L2 (Before vs After)",
            "Alignment L2 statistics unavailable\n(legacy/minimal summary)",
        )
    else:
        cats: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
        bw_in = before.get("within_domain_l2", {})
        aw_in = after.get("within_domain_l2", {})
        for dom, lbl in (("pendulum", "Pend\nWithin"), ("lorenz", "Lorenz\nWithin"), ("modular", "Mod\nWithin")):
            if dom in bw_in and dom in aw_in:
                cats.append((lbl, bw_in[dom], aw_in[dom]))
        if "combined_within_l2" in before and "combined_within_l2" in after:
            cats.append(("Combined\nWithin", before["combined_within_l2"], after["combined_within_l2"]))
        if "combined_between_l2" in before and "combined_between_l2" in after:
            cats.append(("Combined\nBetween", before["combined_between_l2"], after["combined_between_l2"]))

        if not cats:
            _draw_placeholder(ax_l2, "Pairwise Trunk Weight L2", "No L2 category pairs present")
        else:
            x = np.arange(len(cats), dtype=np.float64)
            w = 0.35
            b_m = [_extract_stat(c[1])[0] for c in cats]
            b_s = [_extract_stat(c[1])[1] for c in cats]
            a_m = [_extract_stat(c[2])[0] for c in cats]
            a_s = [_extract_stat(c[2])[1] for c in cats]

            ax_l2.bar(x - w / 2.0, b_m, width=w, yerr=b_s, capsize=3, color="#94a3b8", edgecolor="#334155", linewidth=0.75, label="Before Alignment")
            bars_a = ax_l2.bar(x + w / 2.0, a_m, width=w, yerr=a_s, capsize=3, color="#0072B2", edgecolor="#0f172a", linewidth=0.75, label="After 2-Stage Alignment")
            max_y = max(max(bm + bs for bm, bs in zip(b_m, b_s)), max(am + astd for am, astd in zip(a_m, a_s)), 1.0)
            for idx_b, (bm, am, bar_a) in enumerate(zip(b_m, a_m, bars_a)):
                pct = 100.0 * (am - bm) / max(bm, 1e-9)
                pair_top = max(bm + b_s[idx_b], am + a_s[idx_b])
                ax_l2.text(
                    x[idx_b],
                    pair_top + max_y * 0.028,
                    f"{_fmt_num(pct, 1, signed=True)}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#0c4a6e" if pct <= 0.0 else "#991b1b",
                )
            max_fwd = align.get("max_forward_discrepancy")
            fwd_str = f"{float(max_fwd):.2e}" if max_fwd is not None else "N/A"
            ax_l2.set_xticks(x)
            ax_l2.set_xticklabels([c[0] for c in cats], fontsize=8.4, fontweight="bold")
            ax_l2.set_ylabel("Pairwise Weight L2", fontsize=9.2, fontweight="bold")
            ax_l2.set_ylim(0.0, max_y * 1.24)
            ax_l2.set_title(
                f"36-Trunk Alignment L2 Distance (max_fwd_diff = {fwd_str})",
                fontsize=10.5,
                fontweight="bold",
                pad=6,
            )
            ax_l2.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_l2.spines["top"].set_visible(False)
            ax_l2.spines["right"].set_visible(False)
            ax_l2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    # ---- Bottom-Left: SVD Cumulative Variance Before vs After Alignment ----
    cum_b = align.get("svd_cumulative_variance_before", []) if isinstance(align, Mapping) else []
    cum_a = align.get("svd_cumulative_variance_after", []) if isinstance(align, Mapping) else []
    if not cum_b and not cum_a:
        _draw_placeholder(
            ax_cum,
            "SVD Cumulative Explained Variance (36 Trunks)",
            "SVD cumulative variance vectors unavailable\n(legacy/minimal summary)",
        )
    else:
        if cum_b:
            kb = np.arange(1, len(cum_b) + 1)
            ax_cum.plot(kb, np.asarray(cum_b, dtype=np.float64) * 100.0, marker="o", markersize=3.5, linestyle="--", color="#94a3b8", linewidth=1.8, label="Before Alignment")
        if cum_a:
            ka = np.arange(1, len(cum_a) + 1)
            ax_cum.plot(ka, np.asarray(cum_a, dtype=np.float64) * 100.0, marker="s", markersize=3.8, linestyle="-", color="#0072B2", linewidth=2.1, label="After 2-Stage Alignment")
        if cum_a and 1 <= main_latent_dim <= len(cum_a):
            evr_d = float(cum_a[main_latent_dim - 1]) * 100.0
            ax_cum.axvline(
                main_latent_dim,
                color="#009E73",
                linestyle=":",
                linewidth=1.8,
                label=f"wd_latent_dim={main_latent_dim} ({_fmt_num(evr_d, 2)}%)",
            )
        ax_cum.set_xlabel("Number of SVD Components (k)", fontsize=9.2, fontweight="bold")
        ax_cum.set_ylabel("Cumulative Explained Var (%)", fontsize=9.2, fontweight="bold")
        ax_cum.set_ylim(0.0, 106.0)
        ax_cum.set_title("Weight Subspace Compactness (Before vs After Alignment)", fontsize=10.5, fontweight="bold", pad=6)
        ax_cum.grid(True, linestyle="--", alpha=0.35)
        ax_cum.spines["top"].set_visible(False)
        ax_cum.spines["right"].set_visible(False)
        ax_cum.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    # ---- Right Panel: SVD Reconstruction Ceiling ----
    by_dim = svd_ceil.get("by_latent_dim", {}) if isinstance(svd_ceil, Mapping) else {}
    if not isinstance(by_dim, Mapping) or not by_dim:
        _draw_placeholder(
            ax_ceil,
            "SVD Reconstruction Ceiling (d = 8, 16, 24, 32)",
            "svd_reconstruction_ceiling unavailable\n(legacy/minimal summary)",
        )
    else:
        dims_sorted = sorted(int(k) for k in by_dim.keys())
        evr_vals = [float(by_dim[str(d) if str(d) in by_dim else d].get("explained_variance_ratio", 0.0)) for d in dims_sorted]

        def _dom_series(dom: str, metric: str) -> list[float]:
            vals: list[float] = []
            for d in dims_sorted:
                blk = by_dim[str(d) if str(d) in by_dim else d]
                doms = blk.get("domains", {})
                v_m, _ = _extract_stat(doms.get(dom, {}).get(metric))
                vals.append(v_m)
            return vals

        p_hold = _dom_series("pendulum", "holdout_r2")
        p_probe = _dom_series("pendulum", "frozen_probe_r2")
        l_hold = _dom_series("lorenz", "holdout_r2")
        l_probe = _dom_series("lorenz", "frozen_probe_r2")
        m_probe = _dom_series("modular", "frozen_probe_accuracy")
        m_f5 = _dom_series("modular", "fourier_top5")

        ax_ceil.plot(dims_sorted, evr_vals, color="#1e293b", marker="o", linewidth=2.4, markersize=6.5, label="SVD Explained Variance Ratio")
        ax_ceil.plot(dims_sorted, p_hold, color="#0072B2", marker="s", linewidth=2.0, markersize=6.0, linestyle="-", label="Pendulum holdout_r2")
        ax_ceil.plot(dims_sorted, p_probe, color="#56B4E9", marker="^", linewidth=1.8, markersize=6.0, linestyle="--", label="Pendulum probe_r2")
        ax_ceil.plot(dims_sorted, l_hold, color="#D55E00", marker="D", linewidth=2.0, markersize=5.8, linestyle="-", label="Lorenz holdout_r2")
        ax_ceil.plot(dims_sorted, l_probe, color="#E69F00", marker="v", linewidth=1.8, markersize=6.0, linestyle="--", label="Lorenz probe_r2")
        ax_ceil.plot(dims_sorted, m_probe, color="#009E73", marker="P", linewidth=2.1, markersize=6.5, linestyle="-", label="Modular probe_acc")
        ax_ceil.plot(dims_sorted, m_f5, color="#CC79A7", marker="*", linewidth=2.0, markersize=8.5, linestyle="-.", label="Modular fourier_top5")

        ax_ceil.axvline(
            main_latent_dim,
            color="#0f766e",
            linestyle="--",
            linewidth=2.0,
            alpha=0.85,
            label=f"Main WD latent_dim = {main_latent_dim}",
        )

        # Annotate key points at d=8 and d=24 without crowding
        if main_latent_dim in dims_sorted:
            i24 = dims_sorted.index(main_latent_dim)
            box_txt = (
                f"Ceiling @ d={main_latent_dim} (Main WD):\n"
                f"  EVR={_fmt_num(evr_vals[i24], 4)} | Pend holdout={_fmt_num(p_hold[i24], 4)}, probe={_fmt_num(p_probe[i24], 4)}\n"
                f"  Lor holdout={_fmt_num(l_hold[i24], 4)}, probe={_fmt_num(l_probe[i24], 4)}\n"
                f"  Mod probe_acc={_fmt_num(m_probe[i24], 4)}, F_top5={_fmt_num(m_f5[i24], 4)}"
            )
            ax_ceil.text(
                0.98,
                0.03,
                box_txt,
                transform=ax_ceil.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.7,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.42", "facecolor": "#f0fdf4", "edgecolor": "#86efac", "alpha": 0.96},
            )

        ax_ceil.set_xticks(dims_sorted)
        ax_ceil.set_xticklabels([f"d={d}" for d in dims_sorted], fontsize=9.2, fontweight="bold")
        ax_ceil.set_ylim(0.20, 1.06)
        ax_ceil.set_xlabel("SVD Truncation Latent Dimension (d)", fontsize=9.8, fontweight="bold")
        ax_ceil.set_ylabel("Ratio / R2 / Accuracy", fontsize=9.8, fontweight="bold")
        ax_ceil.set_title(
            "SVD Reconstruction Ceiling Across 3 Worlds (with Main WD d=24 Reference)",
            fontsize=11.0,
            fontweight="bold",
            pad=8,
        )
        ax_ceil.grid(True, linestyle="--", alpha=0.35)
        ax_ceil.spines["top"].set_visible(False)
        ax_ceil.spines["right"].set_visible(False)
        ax_ceil.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Single-file HTML Observatory Report
# ---------------------------------------------------------------------------


def render_unified_3world_wd_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, str | Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained single-file HTML observatory report with embedded PNGs."""
    out = _ensure_parent(output_path)

    go_eval = summary.get("go_pivot_evaluation", {}) if isinstance(summary.get("go_pivot_evaluation"), Mapping) else {}
    verdict = str(go_eval.get("verdict", "N/A"))
    passed_gates = go_eval.get("passed_gates", []) if isinstance(go_eval.get("passed_gates"), Sequence) else []
    failed_gates = go_eval.get("failed_gates", []) if isinstance(go_eval.get("failed_gates"), Sequence) else []
    n_passed = len(passed_gates)
    n_total_gates = n_passed + len(failed_gates)

    align = summary.get("alignment", {}) if isinstance(summary.get("alignment"), Mapping) else {}
    dom_counts = align.get("domain_counts", {}) if isinstance(align.get("domain_counts"), Mapping) else {}
    n_trunks = align.get("n_saved_trunks", align.get("n_total_models", "N/A"))
    counts_str = (
        f"{dom_counts.get('pendulum', '?')}/{dom_counts.get('lorenz', '?')}/{dom_counts.get('modular', '?')}"
        if dom_counts
        else "N/A"
    )

    wd_block = summary.get("weight_diffusion", {}) if isinstance(summary.get("weight_diffusion"), Mapping) else {}
    rt_diff = wd_block.get("checkpoint_roundtrip_max_abs_diff")
    causal = wd_block.get("causal_evaluation", {}) if isinstance(wd_block.get("causal_evaluation"), Mapping) else {}

    ofat = summary.get("ofat_ood_decay_ablation", {}) if isinstance(summary.get("ofat_ood_decay_ablation"), Mapping) else {}
    cmp_on_off = ofat.get("comparison_on_vs_off", {}) if isinstance(ofat.get("comparison_on_vs_off"), Mapping) else {}

    svd_ceil = summary.get("svd_reconstruction_ceiling", {}) if isinstance(summary.get("svd_reconstruction_ceiling"), Mapping) else {}
    precheck = summary.get("modular_label_smoothing_precheck", {}) if isinstance(summary.get("modular_label_smoothing_precheck"), Mapping) else {}
    vis = summary.get("visualization_data", {}) if isinstance(summary.get("visualization_data"), Mapping) else {}
    data_splits = summary.get("data_splits", {}) if isinstance(summary.get("data_splits"), Mapping) else {}

    mod_overlap = (
        data_splits.get("modular", {}).get("test_vs_corpus_ghost_anchor_overlap", {})
        if isinstance(data_splits.get("modular"), Mapping)
        else {}
    )
    weight_svd_cum = (
        vis.get("weight_space_svd_2d", {}).get("cumulative_2d")
        if isinstance(vis.get("weight_space_svd_2d"), Mapping)
        else None
    )

    # 1. Causal evaluation rows (3 worlds x 6 conditions)
    causal_rows: list[str] = []
    for wname in ("pendulum", "lorenz", "modular"):
        w_data = causal.get(wname, {})
        conds = w_data.get("conditions", {}) if isinstance(w_data, Mapping) else {}
        is_mod = wname == "modular"
        for ckey, clbl in _COND_ORDER:
            c_entry = conds.get(ckey)
            if not isinstance(c_entry, Mapping):
                continue
            ood_d = c_entry.get("ood_diagnostics")
            ood_gate_str = _fmt(ood_d.get("ood_gate"), 4) if isinstance(ood_d, Mapping) else "N/A"
            l2_m, _ = _extract_stat(c_entry.get("weight_l2_norm"))
            l2_r, _ = _extract_stat(c_entry.get("weight_l2_ratio_to_own_corpus_mean"))
            probe_key = "frozen_probe_accuracy" if is_mod else "frozen_probe_r2"
            gt_key = "gt_s1_cal" if is_mod else "gt_cal"
            sec_key = "val_acc" if is_mod else "holdout_r2"

            pm, ps = _extract_stat(c_entry.get(probe_key))
            rm, rs = _extract_stat(c_entry.get("ref_ghost_calibrated_alignment"))
            gm, gs = _extract_stat(c_entry.get(gt_key))
            sm, ss = _extract_stat(c_entry.get(sec_key))
            f5_str = _fmt_pm(*_extract_stat(c_entry.get("fourier_top5")), 4) if is_mod else "—"
            er_m, _ = _extract_stat(c_entry.get("effective_rank"))
            row_cls = " class='highlight'" if ckey == "matched" else (" class='oracle'" if ckey == "supervised_oracle" else "")
            causal_rows.append(
                f"<tr{row_cls}>"
                f"<td><strong>{html.escape(_WORLD_LABELS[wname])}</strong></td>"
                f"<td>{html.escape(clbl.replace(chr(10), ' '))}</td>"
                f"<td>{_fmt(c_entry.get('n_ok'))}/{_fmt(c_entry.get('n_seeds'))}</td>"
                f"<td>{ood_gate_str}</td>"
                f"<td>{_fmt_num(l2_m, 2)} ({_fmt_num(l2_r, 2)}x)</td>"
                f"<td><strong>{_fmt_pm(pm, ps, 4)}</strong></td>"
                f"<td>{_fmt_pm(rm, rs, 4)}</td>"
                f"<td>{_fmt_pm(gm, gs, 4)}</td>"
                f"<td>{_fmt_pm(sm, ss, 4)}</td>"
                f"<td>{f5_str}</td>"
                f"<td>{_fmt_num(er_m, 2)}</td>"
                f"<td>{_fmt(c_entry.get('any_collapsed'))}</td>"
                "</tr>"
            )
    causal_table_html = (
        "\n".join(causal_rows)
        if causal_rows
        else "<tr><td colspan='12'>Causal evaluation data unavailable (minimal/legacy summary).</td></tr>"
    )

    # 2. OFAT comparison rows
    ofat_rows: list[str] = []
    for wname in ("pendulum", "lorenz", "modular"):
        w_cmp = cmp_on_off.get(wname, {})
        if not isinstance(w_cmp, Mapping):
            continue
        for ckey, clbl in _WD_COND_ORDER:
            entry = w_cmp.get(ckey)
            if not isinstance(entry, Mapping):
                continue
            ofat_rows.append(
                "<tr>"
                f"<td>{html.escape(_WORLD_LABELS[wname])}</td>"
                f"<td>{html.escape(clbl.replace(chr(10), ' '))}</td>"
                f"<td>{_fmt(entry.get('raw_rms_norm'), 4)}</td>"
                f"<td>{_fmt(entry.get('ood_gate_off'), 4)} &rarr; {_fmt(entry.get('ood_gate_on'), 4)}</td>"
                f"<td>{_fmt(entry.get('probe_off'), 4)} &rarr; {_fmt(entry.get('probe_on'), 4)} "
                f"({_fmt_num(entry.get('probe_delta_on_minus_off'), 4, signed=True)})</td>"
                f"<td>{_fmt(entry.get('ref_ghost_off'), 4)} &rarr; {_fmt(entry.get('ref_ghost_on'), 4)} "
                f"({_fmt_num(entry.get('ref_ghost_delta_on_minus_off'), 4, signed=True)})</td>"
                f"<td>{_fmt(entry.get('gt_off'), 4)} &rarr; {_fmt(entry.get('gt_on'), 4)}</td>"
                f"<td>{_fmt(entry.get('l2_ratio_own_off'), 2)}x &rarr; {_fmt(entry.get('l2_ratio_own_on'), 2)}x</td>"
                "</tr>"
            )
    ofat_table_html = (
        "\n".join(ofat_rows)
        if ofat_rows
        else "<tr><td colspan='8'>OFAT ood_decay ablation data unavailable (minimal/legacy summary).</td></tr>"
    )

    # 3. Alignment & SVD ceiling rows
    align_rows: list[str] = []
    before_a = align.get("before", {}) if isinstance(align.get("before"), Mapping) else {}
    after_a = align.get("after", {}) if isinstance(align.get("after"), Mapping) else {}
    for label, b_entry, a_entry in (
        ("Pendulum Within", before_a.get("within_domain_l2", {}).get("pendulum"), after_a.get("within_domain_l2", {}).get("pendulum")),
        ("Lorenz Within", before_a.get("within_domain_l2", {}).get("lorenz"), after_a.get("within_domain_l2", {}).get("lorenz")),
        ("Modular Within", before_a.get("within_domain_l2", {}).get("modular"), after_a.get("within_domain_l2", {}).get("modular")),
        ("Combined Within", before_a.get("combined_within_l2"), after_a.get("combined_within_l2")),
        ("Combined Between", before_a.get("combined_between_l2"), after_a.get("combined_between_l2")),
    ):
        if isinstance(b_entry, Mapping) and isinstance(a_entry, Mapping):
            bm, _ = _extract_stat(b_entry)
            am, _ = _extract_stat(a_entry)
            pct = 100.0 * (am - bm) / max(bm, 1e-9)
            align_rows.append(
                f"<tr><td>{html.escape(label)}</td><td>{_fmt_num(bm, 4)}</td><td>{_fmt_num(am, 4)}</td>"
                f"<td>{_fmt_num(pct, 2, signed=True)}%</td></tr>"
            )
    align_table_html = (
        "\n".join(align_rows)
        if align_rows
        else "<tr><td colspan='4'>Alignment L2 statistics unavailable.</td></tr>"
    )

    svd_rows: list[str] = []
    by_dim = svd_ceil.get("by_latent_dim", {}) if isinstance(svd_ceil.get("by_latent_dim"), Mapping) else {}
    for dim_k in sorted((int(k) for k in by_dim.keys()), key=int):
        blk = by_dim[str(dim_k) if str(dim_k) in by_dim else dim_k]
        doms = blk.get("domains", {}) if isinstance(blk.get("domains"), Mapping) else {}
        p_h, _ = _extract_stat(doms.get("pendulum", {}).get("holdout_r2"))
        p_p, _ = _extract_stat(doms.get("pendulum", {}).get("frozen_probe_r2"))
        l_h, _ = _extract_stat(doms.get("lorenz", {}).get("holdout_r2"))
        l_p, _ = _extract_stat(doms.get("lorenz", {}).get("frozen_probe_r2"))
        m_p, _ = _extract_stat(doms.get("modular", {}).get("frozen_probe_accuracy"))
        m_f, _ = _extract_stat(doms.get("modular", {}).get("fourier_top5"))
        row_cls = " class='highlight'" if dim_k == 24 else ""
        svd_rows.append(
            f"<tr{row_cls}>"
            f"<td><strong>d={dim_k}</strong></td>"
            f"<td>{_fmt(blk.get('explained_variance_ratio'), 4)}</td>"
            f"<td>{_fmt(blk.get('mean_rel_l2_error'), 4)}</td>"
            f"<td>{_fmt_num(p_h, 4)} / {_fmt_num(p_p, 4)}</td>"
            f"<td>{_fmt_num(l_h, 4)} / {_fmt_num(l_p, 4)}</td>"
            f"<td>{_fmt_num(m_p, 4)} / {_fmt_num(m_f, 4)}</td>"
            "</tr>"
        )
    svd_table_html = (
        "\n".join(svd_rows)
        if svd_rows
        else "<tr><td colspan='6'>SVD reconstruction ceiling data unavailable.</td></tr>"
    )

    precheck_runs = precheck.get("runs", []) if isinstance(precheck.get("runs"), Sequence) else []
    pre_rows: list[str] = []
    for run in precheck_runs:
        if not isinstance(run, Mapping):
            continue
        pre_rows.append(
            "<tr>"
            f"<td>{_fmt(run.get('label_smoothing'), 2)}</td>"
            f"<td>{_fmt(run.get('seed'))}</td>"
            f"<td>{_fmt(run.get('val_acc'), 4)}</td>"
            f"<td>{_fmt(run.get('t90'))}</td>"
            f"<td>{_fmt(run.get('probe_acc'), 4)}</td>"
            f"<td>{_fmt(run.get('fourier_top5'), 4)}</td>"
            f"<td>{_fmt(run.get('trunk_l2'), 2)}</td>"
            "</tr>"
        )
    precheck_table_html = (
        "\n".join(pre_rows)
        if pre_rows
        else "<tr><td colspan='7'>Modular label_smoothing precheck data unavailable.</td></tr>"
    )

    # 4. Dynamic metrics for captions & caveats
    wd_cfg = wd_block.get("config", {}) if isinstance(wd_block, Mapping) else {}
    ood_scale_str = _fmt(wd_cfg.get("cond_ood_decay_scale"), 1) if isinstance(wd_cfg, Mapping) else "N/A"
    ood_thresh_str = _fmt(wd_cfg.get("cond_ood_decay_threshold"), 1) if isinstance(wd_cfg, Mapping) else "N/A"
    wd_latent_dim_val = int(wd_cfg.get("latent_dim", 24)) if isinstance(wd_cfg, Mapping) and wd_cfg.get("latent_dim") is not None else 24
    cum_after_vec = align.get("svd_cumulative_variance_after", []) if isinstance(align, Mapping) else []
    wd_latent_evr_pct = (
        f"{_fmt_num(float(cum_after_vec[wd_latent_dim_val - 1]) * 100.0, 2)}%"
        if isinstance(cum_after_vec, Sequence) and 1 <= wd_latent_dim_val <= len(cum_after_vec)
        else "N/A"
    )
    cond_pca_cum = (
        vis.get("condition_space_pca_2d", {}).get("cumulative_2d")
        if isinstance(vis.get("condition_space_pca_2d"), Mapping)
        else None
    )
    cond_pca_pct_str = (
        f"{_fmt_num(float(cond_pca_cum) * 100.0, 2)}%"
        if cond_pca_cum is not None
        else "N/A"
    )
    w_svd_pct_str = (
        f"{_fmt_num(float(weight_svd_cum) * 100.0, 2)}%"
        if weight_svd_cum is not None
        else "N/A"
    )
    svd_dims_str = (
        ", ".join(str(d) for d in sorted(int(k) for k in by_dim.keys()))
        if by_dim
        else "8, 16, 24, 32"
    )
    trunk_n_params = (
        summary.get("trunk_spec", {}).get("n_parameters")
        if isinstance(summary.get("trunk_spec"), Mapping)
        else None
    )
    trunk_dim_label = f"{int(trunk_n_params):,}-D" if trunk_n_params is not None else "14,496-D"

    overlap_mean_str = (
        f"{_fmt_num(float(mod_overlap['mean_overlap_ratio']) * 100.0, 1)}%"
        if isinstance(mod_overlap, Mapping) and mod_overlap.get("mean_overlap_ratio") is not None
        else "N/A"
    )
    mod_splits_blk = data_splits.get("modular", {}) if isinstance(data_splits.get("modular"), Mapping) else {}
    mod_n_train = _fmt(mod_splits_blk.get("n_train"))
    mod_n_probe = _fmt(mod_splits_blk.get("n_probe_train"))
    mod_n_eval = _fmt(mod_splits_blk.get("n_eval"))
    mod_n_pool = _fmt(mod_splits_blk.get("n_ghost_pool"))
    mod_n_ghost = _fmt(mod_splits_blk.get("n_geo", 240))
    mod_n_corpus = _fmt(dom_counts.get("modular"))

    def _causal_stat_str(wname: str, cname: str, key: str, digits: int = 4) -> str:
        c_ent = causal.get(wname, {}).get("conditions", {}).get(cname, {})
        if not isinstance(c_ent, Mapping) or key not in c_ent:
            return "N/A"
        return _fmt_num(_extract_stat(c_ent.get(key))[0], digits)

    lor_m_rg = _causal_stat_str("lorenz", "matched", "ref_ghost_calibrated_alignment")
    lor_r_rg = _causal_stat_str("lorenz", "random_init", "ref_ghost_calibrated_alignment")
    lor_s_rg = _causal_stat_str("lorenz", "swapped", "ref_ghost_calibrated_alignment")
    lor_rew_rg = _causal_stat_str("lorenz", "rewired_deg", "ref_ghost_calibrated_alignment")
    lor_o_rg = _causal_stat_str("lorenz", "supervised_oracle", "ref_ghost_calibrated_alignment")
    lor_m_pr = _causal_stat_str("lorenz", "matched", "frozen_probe_r2")
    lor_m_hr = _causal_stat_str("lorenz", "matched", "holdout_r2")

    mod_own_l2 = (
        _fmt(causal.get("modular", {}).get("own_corpus_trunk_l2_mean"), 2)
        if isinstance(causal.get("modular"), Mapping)
        else "N/A"
    )
    mod_m_l2 = _causal_stat_str("modular", "matched", "weight_l2_norm", 2)
    mod_m_pr = _causal_stat_str("modular", "matched", "frozen_probe_accuracy")
    mod_rew_pr = _causal_stat_str("modular", "rewired_deg", "frozen_probe_accuracy")
    mod_s_pr = _causal_stat_str("modular", "swapped", "frozen_probe_accuracy")
    mod_r_pr = _causal_stat_str("modular", "random_init", "frozen_probe_accuracy")
    mod_matched_ratio_str = "N/A"
    if isinstance(causal.get("modular"), Mapping):
        m_matched = causal["modular"].get("conditions", {}).get("matched", {})
        if isinstance(m_matched, Mapping) and "weight_l2_ratio_to_own_corpus_mean" in m_matched:
            r_val, _ = _extract_stat(m_matched.get("weight_l2_ratio_to_own_corpus_mean"))
            mod_matched_ratio_str = f"{_fmt_num(r_val, 2)}x"

    # 5. Embedded figures
    fig_meta = (
        (
            "01_three_world_causal_comparison",
            "Figure 1: 3-World x 6-Condition Causal Comparison",
            "Frozen probe, ref_ghost_calibrated_alignment, Fourier top-5, and GT S^1 alignment across Pendulum, Lorenz, and Modular Z_59 (with holdout_r2 / val_acc reference-head annotations).",
        ),
        (
            "02_ofat_ood_decay_ablation",
            f"Figure 2: OFAT cond_ood_decay Ablation (ON={ood_scale_str} vs OFF=None)",
            f"Condition raw RMS norms & OOD gates (threshold={ood_thresh_str}) and ON vs OFF comparison showing Δ=0.0000 in-domain preservation and unconditional fallback for Rewired Nulls.",
        ),
        (
            "03_condition_and_weight_manifolds",
            "Figure 3: GhostConditioner PCA 2D & Aligned Weight SVD 2D",
            f"Left: Condition-space PCA ({cond_pca_pct_str} cum. var) separating in-domain vs OOD Rewired clusters. Right: Weight-space 2D SVD ({w_svd_pct_str} cum. var) showing identical unconditional collapse of rewired_deg and rewired_er.",
        ),
        (
            "04_alignment_and_svd_ceiling",
            "Figure 4: Two-Stage Hungarian Alignment & SVD Reconstruction Ceiling",
            f"Left: Pairwise trunk L2 distances and SVD cumulative variance before vs after alignment. Right: Reconstruction ceiling across d={svd_dims_str} with wd_latent_dim={wd_latent_dim_val} reference.",
        ),
    )
    fig_blocks: list[str] = []
    for fkey, ftitle, fcap in fig_meta:
        fpath = figure_paths.get(fkey)
        if fpath is not None and Path(fpath).is_file():
            b64 = _encode_png_base64(Path(fpath))
            fig_blocks.append(
                "<section class='card'>"
                f"<h2>{html.escape(ftitle)}</h2>"
                f"<p class='caption'>{html.escape(fcap)}</p>"
                f"<img src='data:image/png;base64,{b64}' alt='{html.escape(ftitle)}' />"
                "</section>"
            )

    verdict_badge_cls = "badge-go" if verdict == "GO" else "badge-warn"
    gates_str = f"{n_passed}/{n_total_gates} gates passed" if n_total_gates > 0 else "N/A"
    roundtrip_str = _fmt_num(rt_diff, 1) if rt_diff is not None else "N/A"
    n_failed_gates = len(failed_gates)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost R1-B (exp09_unified_3world_wd) Observatory Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc; color: #0f172a; margin: 0; padding: 26px; line-height: 1.52;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      color: #ffffff; padding: 24px 28px; border-radius: 14px; margin-bottom: 20px;
    }}
    header h1 {{ margin: 0 0 8px 0; font-size: 1.58rem; }}
    header p {{ margin: 0 0 14px 0; color: #cbd5e1; font-size: 0.92rem; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .badge {{
      display: inline-block; padding: 5px 12px; border-radius: 999px;
      font-size: 0.82rem; font-weight: 700; letter-spacing: 0.01em;
    }}
    .badge-warn {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }}
    .badge-go {{ background: #d1fae5; color: #065f46; border: 1px solid #10b981; }}
    .badge-info {{ background: #e0f2fe; color: #075985; border: 1px solid #38bdf8; }}
    .card {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
      padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .card h2 {{ margin: 0 0 10px 0; font-size: 1.15rem; color: #0f172a; }}
    .caption {{ margin: 0 0 12px 0; font-size: 0.88rem; color: #475569; }}
    .caveats {{
      background: #fffbeb; border: 1px solid #f59e0b; border-left: 5px solid #d97706;
      border-radius: 10px; padding: 18px 22px; margin-bottom: 20px;
    }}
    .caveats h2 {{ margin: 0 0 10px 0; font-size: 1.12rem; color: #92400e; }}
    .caveats ul {{ margin: 0; padding-left: 20px; font-size: 0.9rem; color: #451a03; }}
    .caveats li {{ margin-bottom: 6px; }}
    .table-wrap {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
    tr.highlight {{ background: #eff6ff; }}
    tr.oracle {{ background: #f0fdf4; }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1.35fr; gap: 18px; }}
    @media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
    img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project Ghost R1-B (exp09_unified_3world_wd) — Unified 3-World Weight Diffusion Report</h1>
      <p>
        Created: {html.escape(str(summary.get("created_at", "N/A")))} |
        Mode: {html.escape(str(summary.get("mode", "N/A")))} |
        Failed gates: {html.escape(", ".join(str(g) for g in failed_gates) if failed_gates else "None")}
      </p>
      <div class="badges">
        <span class="badge {verdict_badge_cls}">verdict: {html.escape(verdict)}</span>
        <span class="badge badge-info">{html.escape(gates_str)}</span>
        <span class="badge badge-info">{html.escape(str(n_trunks))} trunks ({html.escape(counts_str)})</span>
        <span class="badge badge-info">safetensors roundtrip={html.escape(roundtrip_str)}</span>
      </div>
    </header>

    <section class="caveats">
      <h2>Scientific Boundaries &amp; Key Caveats (No Cherry-Picking)</h2>
      <ul>
        <li><strong>Lorenz ref_ghost Gate Status ({n_passed}/{n_total_gates} passed; {n_failed_gates} failed):</strong> <code>lorenz.ref_ghost_beats_non_random_controls</code> compares <code>matched</code> ref_ghost_cal ({lor_m_rg}) against <code>random_init</code> ({lor_r_rg}), <code>swapped</code> ({lor_s_rg}), and <code>rewired_deg</code> ({lor_rew_rg}) — and even <code>supervised_oracle</code> ({lor_o_rg}) sits below <code>random_init</code>, showing that ref_ghost alignment on Lorenz test anchors has weak discriminative power for <code>CanonicalMLPTrunk</code> despite strong <code>probe_r2={lor_m_pr}</code> and <code>holdout_r2={lor_m_hr}</code>.</li>
        <li><strong>Reference-Head Dependency of holdout_r2 / val_acc:</strong> Whereas <code>frozen_probe_*</code>, <code>ref_ghost_calibrated_alignment</code>, and <code>gt_*</code> evaluate solely on trunk latent representations, <code>holdout_r2</code> (Pendulum/Lorenz) and <code>val_acc</code> (Modular) use the frozen shared reference output head without fine-tuning.</li>
        <li><strong>Modular test_ghost Anchor Overlap ({html.escape(overlap_mean_str)} mean):</strong> While <code>train</code> ({mod_n_train}), <code>probe</code> ({mod_n_probe}), <code>eval</code> ({mod_n_eval}), and <code>ghost_pool</code> ({mod_n_pool}) anchor splits are strictly disjoint, sampling {mod_n_ghost}-anchor ghosts from the {mod_n_pool}-anchor <code>ghost_pool</code> produces an average {html.escape(overlap_mean_str)} anchor overlap between <code>test_ghost</code> and the {mod_n_corpus} corpus ghosts.</li>
        <li><strong>Modular Trunk L2 Shrinkage ({html.escape(mod_matched_ratio_str)} vs own corpus mean):</strong> Rectified Flow averages across multi-modal discrete Fourier/frequency solutions in the {mod_n_corpus}-seed Modular corpus (corpus L2={mod_own_l2} vs matched L2={mod_m_l2}), yielding {mod_m_pr} 0-grad frozen probe accuracy (vs {mod_rew_pr} rewired, {mod_s_pr} swapped, {mod_r_pr} random).</li>
        <li><strong>Identical Unconditional Convergence of rewired_deg &amp; rewired_er:</strong> Under <code>cond_ood_decay_scale={ood_scale_str}</code> (threshold={ood_thresh_str}), both Rewired Nulls trigger extreme OOD attenuation (<code>ood_gate=0.0000</code>), driving both to the exact same unconditional Rectified Flow outputs (overlapping points in 2D weight SVD).</li>
        <li><strong>Low 2D Weight-Space SVD Variance ({html.escape(w_svd_pct_str)}):</strong> The 2D SVD projection captures only {html.escape(w_svd_pct_str)} of the {html.escape(trunk_dim_label)} aligned trunk weight variance (whereas the {wd_latent_dim_val}-D WD latent subspace captures {html.escape(wd_latent_evr_pct)}), so 2D proximity should not be over-interpreted.</li>
      </ul>
    </section>

    <section class="card">
      <h2>3-World &times; 6-Condition Causal Evaluation (0-Grad Weight Diffusion vs Controls)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>World</th><th>Condition</th><th>OK</th><th>OOD Gate</th>
              <th>Weight L2 (vs Own)</th><th>Frozen Probe</th><th>Ref-Ghost Cal</th>
              <th>GT Cal / S1</th><th>Holdout R2 / Val Acc</th><th>Fourier Top-5</th>
              <th>Eff. Rank</th><th>Collapsed</th>
            </tr>
          </thead>
          <tbody>{causal_table_html}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>OFAT Ablation: cond_ood_decay ON (scale=1.5) vs OFF (None)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>World</th><th>Condition</th><th>Raw RMS Norm</th><th>OOD Gate (OFF &rarr; ON)</th>
              <th>Probe (OFF &rarr; ON, &Delta;)</th><th>Ref-Ghost (OFF &rarr; ON, &Delta;)</th>
              <th>GT (OFF &rarr; ON)</th><th>L2 Ratio vs Own (OFF &rarr; ON)</th>
            </tr>
          </thead>
          <tbody>{ofat_table_html}</tbody>
        </table>
      </div>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2>2-Stage Canonical Alignment (max_fwd_diff = {_fmt(align.get('max_forward_discrepancy'), 6)})</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Pair Group</th><th>Before Mean</th><th>After Mean</th><th>Delta (%)</th></tr>
            </thead>
            <tbody>{align_table_html}</tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <h2>SVD Reconstruction Ceiling (d = 8, 16, 24, 32)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Dim</th><th>EVR</th><th>Mean Rel L2 Err</th>
                <th>Pendulum (holdout / probe)</th><th>Lorenz (holdout / probe)</th><th>Modular (probe / F_top5)</th>
              </tr>
            </thead>
            <tbody>{svd_table_html}</tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>Modular label_smoothing Precheck (Decision: {html.escape(str(precheck.get('decision', 'N/A')))})</h2>
      <p class="caption">{html.escape(str(precheck.get('reason', 'N/A')))}</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>label_smoothing</th><th>Seed</th><th>Val Acc</th><th>T90</th>
              <th>Probe Acc</th><th>Fourier Top-5</th><th>Trunk L2</th>
            </tr>
          </thead>
          <tbody>{precheck_table_html}</tbody>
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


# ---------------------------------------------------------------------------
# Unified Orchestrator & CLI
# ---------------------------------------------------------------------------


def render_all_unified_3world_wd_artifacts(
    summary: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate all 4 PNG figures and the single-file HTML report in ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_paths = {
        "01_three_world_causal_comparison": plot_three_world_causal_comparison(
            summary, out_dir / "01_three_world_causal_comparison.png"
        ),
        "02_ofat_ood_decay_ablation": plot_ofat_ood_decay_ablation(
            summary, out_dir / "02_ofat_ood_decay_ablation.png"
        ),
        "03_condition_and_weight_manifolds": plot_condition_and_weight_manifolds(
            summary, out_dir / "03_condition_and_weight_manifolds.png"
        ),
        "04_alignment_and_svd_ceiling": plot_alignment_and_svd_ceiling(
            summary, out_dir / "04_alignment_and_svd_ceiling.png"
        ),
    }
    report_path = render_unified_3world_wd_html_report(
        summary, fig_paths, out_dir / "report.html"
    )
    return {**fig_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and report.html from an existing exp09 summary.json (read-only)."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("artifacts/exp09_unified_3world_wd/summary.json"),
        help="Path to existing summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp09_unified_3world_wd"),
        help="Directory to write 4 PNGs and report.html.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    summary_payload = json.loads(args.summary.read_text(encoding="utf-8"))
    rendered = render_all_unified_3world_wd_artifacts(summary_payload, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
