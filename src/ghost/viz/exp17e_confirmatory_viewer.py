"""Headless P-6 visualization and standalone HTML report builder for ``exp17e``.

Renders 4 high-resolution (300 DPI) Okabe-Ito colorblind-safe figures and a
self-contained base64-embedded ``report.html`` strictly from ``summary.json``
(read-only).

Hard invariants (INV-1 / P-6):
- Forces ``matplotlib.use("Agg")`` before importing ``pyplot``.
- ZERO imports from ``ghost.worlds``, ``ghost.probe``, ``scipy``, ``sklearn``,
  ``pickle``, ``torch``, or ``transformers``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- 100% dynamic data binding from ``summary.json`` (no hardcoded model names,
  scenario names, run numbers, or static verdict prose).
- Signed-zero normalization (``-0.000``, ``-0.00``, ``-0.0%`` never appear).
- Graceful fallback placeholders for empty, minimal, or legacy payloads.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ghost.viz._common import (
    _encode_png_base64,
    _ensure_parent,
    _fmt,
    _fmt_num,
    _fmt_pm,
    _normalize_zero,
)

# Okabe-Ito colorblind-friendly palette
_OI_BLUE = "#0072B2"
_OI_SKY = "#56B4E9"
_OI_VERMILION = "#D55E00"
_OI_ORANGE = "#E69F00"
_OI_GREEN = "#009E73"
_OI_PURPLE = "#CC79A7"
_OI_YELLOW = "#F0E442"
_OI_SLATE = "#64748b"
_OI_DARK = "#1e293b"
_OI_MUTED = "#94a3b8"


# ---------------------------------------------------------------------------
# Safe Parsing & Text Hygiene Helpers
# ---------------------------------------------------------------------------


def _as_map(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _as_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else []


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return _normalize_zero(fv, 8) if math.isfinite(fv) else default


def _to_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _nested(mapping: Any, *keys: str) -> Any:
    cur: Any = mapping
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _nested_float(mapping: Any, *keys: str, default: float | None = None) -> float | None:
    return _to_float(_nested(mapping, *keys), default)


def _clean_text_zero(text: str) -> str:
    for pat, repl in (
        ("-0.0000", "0.0000"),
        ("-0.000", "0.000"),
        ("-0.00", "0.00"),
        ("-0.0%", "0.0%"),
    ):
        text = text.replace(pat, repl)
    return text


def _short_label(raw: str, max_len: int = 26) -> str:
    text = str(raw).replace("__", " / ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "..."


def _fmt_sci_or_num(val: Any, digits: int = 4, none_str: str = "N/A") -> str:
    fv = _to_float(val)
    if fv is None:
        return none_str
    if fv == 0.0:
        return "0.0"
    if abs(fv) < 1e-3 or abs(fv) >= 1e4:
        return _clean_text_zero(f"{fv:.2e}")
    return _fmt_num(fv, digits)


def _parse_alpha_tag(tag: str) -> float | None:
    raw = str(tag).strip()
    if not raw:
        return None
    if raw.startswith("a") and len(raw) > 1 and (raw[1].isdigit() or raw[1] == "m"):
        raw = raw[1:]
    if raw.startswith("m"):
        raw = "-" + raw[1:]
    raw = raw.replace("p", ".")
    return _to_float(raw)


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "linewidth": 0.9,
        },
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def _get_gate_bundle(summary: Mapping[str, Any]) -> tuple[Mapping[str, Any], str, str, int, int]:
    g_root = _as_map(summary.get("gates"))
    gates_map = _as_map(g_root.get("gates"))
    verdict = str(summary.get("verdict") or g_root.get("verdict") or "N/A")
    branch = str(_nested(summary, "branch_classification", "branch") or g_root.get("branch") or "N/A")
    n_passed = sum(1 for g in gates_map.values() if _as_map(g).get("passed") is True)
    n_total = len(gates_map)
    return gates_map, verdict, branch, n_passed, n_total


def _verdict_color(verdict: str) -> str:
    v = str(verdict).upper()
    if v.startswith("CONFIRMED_BRANCH_"):
        return _OI_GREEN
    if v.startswith("UNCONFIRMED_G5_"):
        return _OI_ORANGE
    if v in ("INVALID", "INDETERMINATE"):
        return _OI_VERMILION
    return _OI_SLATE


def _badge_html(passed: Any, true_label: str = "PASS", false_label: str = "FAIL") -> str:
    if passed is True:
        return f'<span class="badge pass">{html.escape(true_label)}</span>'
    if passed is False:
        return f'<span class="badge fail">{html.escape(false_label)}</span>'
    return '<span class="badge info">N/A</span>'


def _verdict_badge_html(verdict: str) -> str:
    v = str(verdict).upper()
    esc = html.escape(verdict)
    if v.startswith("CONFIRMED_BRANCH_"):
        return f'<span class="badge pass">{esc}</span>'
    if v.startswith("UNCONFIRMED_G5_"):
        return f'<span class="badge warn">{esc}</span>'
    if v in ("INVALID", "INDETERMINATE"):
        return f'<span class="badge fail">{esc}</span>'
    return f'<span class="badge info">{esc}</span>'


# ---------------------------------------------------------------------------
# Figure 1: Base vs Instruct Readout & All 12 Causal Controls
# ---------------------------------------------------------------------------


def plot_exp17e_base_vs_instruct_readout_and_controls(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Non-Comm vs Comm Base-to-Instruct TRUE_PUSH & margin_flip across 12 controls + CIs."""
    out = _ensure_parent(output_path)
    steered = _as_map(summary.get("steered_metrics"))
    stats_audit = _as_map(summary.get("stats_audit"))
    _, verdict, branch, n_pass, n_tot = _get_gate_bundle(summary)

    nc_inst_ssm = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "ssm_base", "target_shard"))
    nc_inst_tf = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "tf_base", "target_shard"))
    nc_base_ssm = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_base", "ssm_base", "target_shard"))
    cm_inst_ssm = _as_map(_nested(steered, "mode_a", "commutative", "tf_instruct", "ssm_base", "target_shard"))
    if not nc_inst_ssm:
        nc_inst_ssm = _as_map(_nested(steered, "mode_a", "all", "all_targets", "all_donors", "target_shard"))

    fig = plt.figure(figsize=(18.0, 8.6), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.28, 1.0], wspace=0.25)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.0, 1.0], hspace=0.14)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.0, 1.15], hspace=0.45)

    ax_tp = fig.add_subplot(gs_left[0])
    ax_mf = fig.add_subplot(gs_left[1], sharex=ax_tp)
    ax_ci = fig.add_subplot(gs_right[0])
    ax_pair = fig.add_subplot(gs_right[1])
    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.055, right=0.98)

    # ---- Left (A): All 12 causal conditions (TRUE_PUSH top, margin_flip bottom) ----
    cond_specs: list[tuple[str, str, Mapping[str, Any], str]] = [
        ("Oracle\nFull", "oracle_full", nc_inst_ssm, _OI_DARK),
        ("Oracle\nSub k=8", "oracle_subspace_k8", nc_inst_ssm, _OI_GREEN),
        ("Self\nSheaf", "self_sheaf", nc_inst_ssm, _OI_BLUE),
        ("SSM->\nInst", "cross_arch_transfer", nc_inst_ssm, _OI_SKY),
        ("TFBase->\nInst", "cross_arch_transfer", nc_inst_tf, "#0ea5e9"),
        ("SSM->\nBase", "cross_arch_transfer", nc_base_ssm, _OI_SLATE),
        ("Zero\nOut", "pure_zero_out", nc_inst_ssm, _OI_ORANGE),
        ("Haar\nNull", "haar_random_gauge_null", nc_inst_ssm, "#a855f7"),
        ("Shuf.\nGauge", "shuffled_gauge_null", nc_inst_ssm, _OI_PURPLE),
        ("Rewired\nNull", "rewired_action_null", nc_inst_ssm, _OI_VERMILION),
        ("Unalg.\nDonor", "unaligned_donor", nc_inst_ssm, "#eab308"),
        ("Layer-0\nDonor", "layer0_donor_transfer", nc_inst_ssm, "#94a3b8"),
        ("Norm\nRand", "norm_matched_random", nc_inst_ssm, "#cbd5e1"),
        ("No\nInterv", "no_intervention", nc_inst_ssm, "#e2e8f0"),
    ]

    tp_nc = [_nested_float(sec, ckey, "true_push") for _, ckey, sec, _ in cond_specs]
    mf_nc = [_nested_float(sec, ckey, "margin_flip") for _, ckey, sec, _ in cond_specs]
    tp_cm = [_nested_float(cm_inst_ssm, ckey, "true_push") for _, ckey, _, _ in cond_specs]
    mf_cm = [_nested_float(cm_inst_ssm, ckey, "margin_flip") for _, ckey, _, _ in cond_specs]

    if not any(v is not None for v in tp_nc + mf_nc):
        _draw_placeholder(ax_tp, "(A) Mode A 12-Control TRUE_PUSH", "No steered_metrics available in summary.json")
        _draw_placeholder(ax_mf, "Mode A 12-Control Margin-Flip", "No steered_metrics available in summary.json")
    else:
        xc = np.arange(len(cond_specs), dtype=np.float64)
        w = 0.56
        cols = [c[3] for c in cond_specs]

        # Plot Non-Comm bars + Comm overlay markers
        bars_tp = ax_tp.bar(
            xc,
            [v if v is not None else 0.0 for v in tp_nc],
            width=w,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
            label="Non-Comm (target_shard)",
        )
        cm_tp_pts = [(i, v) for i, v in enumerate(tp_cm) if v is not None]
        if cm_tp_pts:
            ax_tp.scatter(
                [p[0] for p in cm_tp_pts],
                [p[1] for p in cm_tp_pts],
                marker="o",
                s=34,
                facecolor="white",
                edgecolor=_OI_VERMILION,
                linewidth=1.4,
                zorder=6,
                label="Comm Negative Ctrl",
            )
        all_tp = [v for v in tp_nc if v is not None] + [p[1] for p in cm_tp_pts]
        tp_lo = min(0.0, min(all_tp, default=0.0))
        tp_hi = max(0.3, max(all_tp, default=0.5))
        tp_sp = max(tp_hi - tp_lo, 0.3)
        for bar, rv in zip(bars_tp, tp_nc):
            if rv is None:
                continue
            neg = rv < 0.0
            ax_tp.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + (-0.03 * tp_sp if neg else 0.025 * tp_sp),
                _fmt_num(rv, 2, signed=True),
                ha="center",
                va="top" if neg else "bottom",
                fontsize=6.3,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_tp.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_tp.set_ylim(tp_lo - (0.18 * tp_sp if tp_lo < 0 else 0.06), tp_hi + 0.28 * tp_sp)
        ax_tp.set_ylabel("TRUE_PUSH (nats)", fontsize=9.0, fontweight="bold")
        ax_tp.set_title(
            "(A) Non-Comm vs Comm Causal Steering Across All 12 Controls (k=8, alpha=1.0)",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_tp.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_tp.spines["top"].set_visible(False)
        ax_tp.spines["right"].set_visible(False)
        ax_tp.legend(loc="upper right", fontsize=7.2, frameon=True)
        plt.setp(ax_tp.get_xticklabels(), visible=False)

        bars_mf = ax_mf.bar(
            xc,
            [v if v is not None else 0.0 for v in mf_nc],
            width=w,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
        )
        cm_mf_pts = [(i, v) for i, v in enumerate(mf_cm) if v is not None]
        if cm_mf_pts:
            ax_mf.scatter(
                [p[0] for p in cm_mf_pts],
                [p[1] for p in cm_mf_pts],
                marker="o",
                s=34,
                facecolor="white",
                edgecolor=_OI_VERMILION,
                linewidth=1.4,
                zorder=6,
            )
        all_mf = [v for v in mf_nc if v is not None] + [p[1] for p in cm_mf_pts]
        mf_lo = min(0.0, min(all_mf, default=0.0))
        mf_hi = max(0.3, max(all_mf, default=0.5))
        mf_sp = max(mf_hi - mf_lo, 0.3)
        for bar, rv in zip(bars_mf, mf_nc):
            if rv is None:
                continue
            neg = rv < 0.0
            ax_mf.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + (-0.03 * mf_sp if neg else 0.025 * mf_sp),
                _fmt_num(rv, 2, signed=True),
                ha="center",
                va="top" if neg else "bottom",
                fontsize=6.3,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_mf.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_mf.set_ylim(mf_lo - (0.18 * mf_sp if mf_lo < 0 else 0.06), mf_hi + 0.26 * mf_sp)
        ax_mf.set_xticks(xc)
        ax_mf.set_xticklabels([c[0] for c in cond_specs], fontsize=7.0, fontweight="bold")
        ax_mf.set_ylabel("Margin-Flip (nats)", fontsize=9.0, fontweight="bold")
        ax_mf.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_mf.spines["top"].set_visible(False)
        ax_mf.spines["right"].set_visible(False)

    # ---- Top-Right (B): Paired 95% Bootstrap CIs for Instruct - Base (Non-Comm) ----
    nc_cis = _as_map(stats_audit.get("paired_inst_minus_base_noncomm"))
    ci_specs = [
        ("Native Base Acc", "base_native_acc", _OI_DARK),
        ("d75 Ridge Probe", "d75_ridge_probe_acc", _OI_ORANGE),
        ("Oracle k=8 TRUE_PUSH", "oracle_subspace_k8_tp", _OI_GREEN),
        ("Self-Sheaf TRUE_PUSH", "self_sheaf_tp", _OI_BLUE),
        ("SSM->Tgt TRUE_PUSH", "ssm_xarch_tp", _OI_SKY),
        ("TFBase->Tgt TRUE_PUSH", "tf_xarch_tp", _OI_PURPLE),
    ]
    ci_rows = []
    for lbl, key, col in ci_specs:
        blk = _as_map(nc_cis.get(key))
        if blk.get("available"):
            pt = _to_float(blk.get("point_estimate"), 0.0) or 0.0
            lo = _to_float(blk.get("ci_low"), pt) or pt
            hi = _to_float(blk.get("ci_high"), pt) or pt
            ci_rows.append((lbl, pt, lo, hi, col))

    if not ci_rows:
        _draw_placeholder(
            ax_ci,
            "(B) Paired Instruct - Base 95% Bootstrap CIs",
            "No paired Instruct - Base CIs available in summary.json",
        )
    else:
        rows_r = list(reversed(ci_rows))
        yc = np.arange(len(rows_r), dtype=np.float64)
        pts = [r[1] for r in rows_r]
        err_lo = [max(0.0, r[1] - r[2]) for r in rows_r]
        err_hi = [max(0.0, r[3] - r[1]) for r in rows_r]
        ax_ci.errorbar(
            pts,
            yc,
            xerr=[err_lo, err_hi],
            fmt="o",
            ecolor=_OI_DARK,
            elinewidth=1.6,
            capsize=4,
            markersize=6,
            color=_OI_BLUE,
            zorder=4,
        )
        for yv, (lbl, pt, lo, hi, col) in zip(yc, rows_r):
            ax_ci.scatter([pt], [yv], color=col, edgecolor=_OI_DARK, s=46, zorder=5)
            ax_ci.text(
                hi + 0.02,
                yv,
                _clean_text_zero(f"{_fmt_num(pt, 3, signed=True)} [{_fmt_num(lo, 2)}, {_fmt_num(hi, 2)}]"),
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=_OI_DARK,
            )
        ax_ci.axvline(0.0, color=_OI_VERMILION, linestyle="--", linewidth=1.1, zorder=2)
        all_x = [r[2] for r in rows_r] + [r[3] for r in rows_r] + [0.0]
        xlo, xhi = min(all_x), max(all_x)
        xsp = max(xhi - xlo, 0.2)
        ax_ci.set_xlim(xlo - 0.12 * xsp, xhi + 0.65 * xsp)
        ax_ci.set_yticks(yc)
        ax_ci.set_yticklabels([r[0] for r in rows_r], fontsize=7.6, fontweight="bold")
        ax_ci.set_xlabel("Instruct - Base Paired Gain (95% Bootstrap CI)", fontsize=8.6, fontweight="bold")
        ax_ci.set_title("(B) Non-Comm Instruct - Base Paired Gains (95% CI)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_ci.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_ci.spines["top"].set_visible(False)
        ax_ci.spines["right"].set_visible(False)

    # ---- Bottom-Right (C): Directed Donor -> Target Pair TRUE_PUSH (Non-Comm) ----
    nc_pairs = _as_map(_nested(steered, "by_pair", "noncommutative"))
    if not nc_pairs:
        nc_pairs = _as_map(_nested(steered, "by_pair", "all"))
    p_rows = []
    for pkey, raw in sorted(nc_pairs.items()):
        pm = _as_map(raw)
        meta = _as_map(pm.get("meta"))
        conds = _as_map(pm.get("conditions"))
        tp_val = _nested_float(conds, "cross_arch_transfer", "true_push")
        rew_val = _nested_float(conds, "rewired_action_null", "true_push")
        pkind = str(meta.get("pairing_kind") or meta.get("direction") or "pair")
        if tp_val is not None:
            p_rows.append((str(pkey), pkind, tp_val, rew_val))

    if not p_rows:
        _draw_placeholder(
            ax_pair,
            "(C) Directed Donor -> Target Pair TRUE_PUSH",
            "No directed pair metrics available in summary.json",
        )
    else:
        p_rev = list(reversed(p_rows))
        yp = np.arange(len(p_rev), dtype=np.float64)
        kind_colors = {"ssm_to_tf": _OI_SKY, "tf_base_to_tf_instruct": _OI_GREEN, "tf_base_to_tf_base": _OI_SLATE}
        bcols = [kind_colors.get(r[1], _OI_BLUE) for r in p_rev]
        vals = [r[2] for r in p_rev]
        bars_p = ax_pair.barh(yp, vals, height=0.58, color=bcols, edgecolor="#0f172a", linewidth=0.55, zorder=3)
        rew_pts = [(r[3], y) for r, y in zip(p_rev, yp) if r[3] is not None]
        if rew_pts:
            ax_pair.scatter(
                [p[0] for p in rew_pts],
                [p[1] for p in rew_pts],
                marker="|",
                s=95,
                linewidths=2.0,
                color=_OI_VERMILION,
                label="Rewired Null",
                zorder=6,
            )
        all_px = vals + [p[0] for p in rew_pts] + [0.0]
        xlo, xhi = min(all_px), max(all_px)
        xsp = max(xhi - xlo, 0.25)
        for bar, rv in zip(bars_p, vals):
            neg = rv < 0.0
            ax_pair.text(
                rv + (-0.025 * xsp if neg else 0.025 * xsp),
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(rv, 3, signed=True),
                ha="right" if neg else "left",
                va="center",
                fontsize=6.9,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_pair.axvline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_pair.set_yticks(yp)
        ax_pair.set_yticklabels([_short_label(r[0], 30) for r in p_rev], fontsize=7.0, fontweight="bold")
        ax_pair.set_xlim(xlo - 0.16 * xsp, xhi + 0.28 * xsp)
        ax_pair.set_xlabel("Cross-Arch Transfer TRUE_PUSH (nats)", fontsize=8.6, fontweight="bold")
        ax_pair.set_title("(C) Directed Donor -> Target Pairs (Non-Comm)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_pair.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_pair.spines["top"].set_visible(False)
        ax_pair.spines["right"].set_visible(False)
        handles = [
            mpatches.Patch(facecolor=_OI_SKY, edgecolor="#0f172a", label="SSM -> TF"),
            mpatches.Patch(facecolor=_OI_GREEN, edgecolor="#0f172a", label="TF-Base -> TF-Inst"),
            mpatches.Patch(facecolor=_OI_SLATE, edgecolor="#0f172a", label="TF-Base -> TF-Base"),
        ]
        if rew_pts:
            handles.append(plt.Line2D([0], [0], marker="|", color=_OI_VERMILION, linestyle="None", markersize=8, markeredgewidth=2.0, label="Rewired Null"))
        ax_pair.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
            fontsize=6.6,
            frameon=True,
        )

    fig.suptitle(
        _clean_text_zero(
            f"exp17e Base vs Instruct Readout Opening & 12-Control Audit  |  Branch: {branch}  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Double Dissociation (3-Way Contrast), Probe Invariance & Chat Ctrl
# ---------------------------------------------------------------------------


def plot_exp17e_double_dissociation_and_probe_invariance(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 3-way donor contrast, d75% Ridge probe invariance, and chat-template control."""
    out = _ensure_parent(output_path)
    steered = _as_map(summary.get("steered_metrics"))
    probe_roll = _as_map(summary.get("probe_and_rollout"))
    stats_audit = _as_map(summary.get("stats_audit"))
    chat_ctrl = _as_map(summary.get("chat_template_control"))
    models_info = _as_map(summary.get("models"))
    _, verdict, branch, n_pass, n_tot = _get_gate_bundle(summary)

    fig = plt.figure(figsize=(18.0, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.05, 1.0], wspace=0.28)
    ax_dd = fig.add_subplot(gs[0])
    ax_pr = fig.add_subplot(gs[1])
    ax_ch = fig.add_subplot(gs[2])
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.055, right=0.98)

    # ---- Panel A: 3-Way Donor Contrast (SSM-Base->Inst vs TF-Base->Inst vs Instruct-Self) ----
    nc_inst_ssm = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "ssm_base", "target_shard"))
    nc_inst_tf = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "tf_base", "target_shard"))
    nc_inst_all = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "all_donors", "target_shard"))
    nc_base_ssm = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_base", "ssm_base", "target_shard"))

    dd_specs = [
        ("SSM->\nInst", _nested_float(nc_inst_ssm, "cross_arch_transfer", "true_push"), _OI_SKY),
        ("TFBase->\nInst", _nested_float(nc_inst_tf, "cross_arch_transfer", "true_push"), _OI_GREEN),
        ("Instruct\nSelf", _nested_float(nc_inst_all, "self_sheaf", "true_push"), _OI_BLUE),
        ("SSM->\nBase", _nested_float(nc_base_ssm, "cross_arch_transfer", "true_push"), _OI_SLATE),
        ("Haar\nNull", _nested_float(nc_inst_ssm, "haar_random_gauge_null", "true_push"), _OI_PURPLE),
        ("Rewired\nNull", _nested_float(nc_inst_ssm, "rewired_action_null", "true_push"), _OI_VERMILION),
    ]
    if not any(d[1] is not None for d in dd_specs):
        _draw_placeholder(ax_dd, "(A) 3-Way Double-Dissociation Contrast", "No Non-Comm donor contrast data available")
    else:
        xd = np.arange(len(dd_specs), dtype=np.float64)
        vals = [d[1] if d[1] is not None else 0.0 for d in dd_specs]
        bars = ax_dd.bar(xd, vals, width=0.60, color=[d[2] for d in dd_specs], edgecolor="#0f172a", linewidth=0.6, zorder=3)
        ylo = min(0.0, min(vals))
        yhi = max(0.3, max(vals))
        ysp = max(yhi - ylo, 0.3)
        for bar, rv in zip(bars, [d[1] for d in dd_specs]):
            if rv is None:
                continue
            neg = rv < 0.0
            ax_dd.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + (-0.03 * ysp if neg else 0.025 * ysp),
                _fmt_num(rv, 3, signed=True),
                ha="center",
                va="top" if neg else "bottom",
                fontsize=7.0,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_dd.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_dd.set_ylim(ylo - (0.18 * ysp if ylo < 0 else 0.06), yhi + 0.32 * ysp)
        ax_dd.set_xticks(xd)
        ax_dd.set_xticklabels([d[0] for d in dd_specs], fontsize=7.6, fontweight="bold")
        ax_dd.set_ylabel("TRUE_PUSH (nats)", fontsize=9.0, fontweight="bold")
        ax_dd.set_title("(A) 3-Way Donor Contrast (H1 vs H2)", fontsize=10.1, fontweight="bold", pad=8, color=_OI_DARK)
        ax_dd.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_dd.spines["top"].set_visible(False)
        ax_dd.spines["right"].set_visible(False)

        # Static Procrustes gauge cosine callout
        gauge_cos = _as_map(probe_roll.get("static_gauge_alignment_cosine"))
        g_ssm_inst = _nested_float(gauge_cos, "ssm_base_to_instruct", "noncommutative", "test_cos", "mean")
        g_tf_inst = _nested_float(gauge_cos, "tf_base_to_tf_instruct", "noncommutative", "test_cos", "mean")
        g_ssm_base = _nested_float(gauge_cos, "ssm_base_to_base", "noncommutative", "test_cos", "mean")
        callout = _clean_text_zero(
            f"Test Gauge R Cos (Non-Comm):\n"
            f"  SSM->Inst : {_fmt_num(g_ssm_inst, 3)}\n"
            f"  TFB->Inst : {_fmt_num(g_tf_inst, 3)}\n"
            f"  SSM->Base : {_fmt_num(g_ssm_base, 3)}"
        )
        ax_dd.text(
            0.97,
            0.96,
            callout,
            transform=ax_dd.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            family="monospace",
            color=_OI_DARK,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f0f9ff", "edgecolor": _OI_BLUE, "linewidth": 0.8},
        )

    # ---- Panel B: Passive d75% vs d0% Ridge Probe & Delta Probe Invariance ----
    probe_nc = _as_map(_nested(probe_roll, "probe_summary_by_arm_and_body", "noncommutative"))
    if not probe_nc:
        probe_nc = _as_map(_nested(probe_roll, "probe_summary_by_arm_and_body", "all"))
    body_ids = list(_as_list(models_info.get("body_ids"))) or sorted(probe_nc.keys())
    role_by_body = _as_map(models_info.get("role_by_body"))

    if not probe_nc or not body_ids:
        _draw_placeholder(ax_pr, "(B) d75% vs d0% Ridge Probe & Delta", "No Stage 1A probe metrics available")
    else:
        xb = np.arange(len(body_ids), dtype=np.float64)
        w = 0.36
        d75_vals = [
            _nested_float(probe_nc, bid, "d75_ridge_probe_acc", "mean")
            or _nested_float(probe_nc, bid, "d75_ridge_probe_acc")
            or 0.0
            for bid in body_ids
        ]
        d0_vals = [
            _nested_float(probe_nc, bid, "d0_ridge_probe_acc", "mean")
            or _nested_float(probe_nc, bid, "d0_ridge_probe_acc")
            or 0.0
            for bid in body_ids
        ]
        b75 = ax_pr.bar(xb - w / 2.0, d75_vals, width=w, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="d75% Probe", zorder=3)
        b0 = ax_pr.bar(xb + w / 2.0, d0_vals, width=w, color=_OI_MUTED, edgecolor="#0f172a", linewidth=0.55, label="d0% Probe", zorder=3)
        for bar, rv in list(zip(b75, d75_vals)) + list(zip(b0, d0_vals)):
            ax_pr.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + 0.018,
                _fmt_num(rv, 2),
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_pr.set_ylim(0.0, 1.42)
        ax_pr.set_xticks(xb)
        x_lbls = []
        for bid in body_ids:
            r_tag = str(role_by_body.get(bid, "")).replace("target_tf_", "").replace("donor_", "")
            x_lbls.append(f"{_short_label(str(bid), 14)}\n({r_tag})" if r_tag else _short_label(str(bid), 14))
        ax_pr.set_xticklabels(x_lbls, fontsize=6.6, fontweight="bold")
        ax_pr.set_ylabel("CV Ridge Probe Accuracy", fontsize=9.0, fontweight="bold")
        ax_pr.set_title("(B) Passive Ridge Probe & Branch D Check", fontsize=10.1, fontweight="bold", pad=8, color=_OI_DARK)
        ax_pr.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_pr.spines["top"].set_visible(False)
        ax_pr.spines["right"].set_visible(False)
        ax_pr.legend(loc="upper left", fontsize=7.0, frameon=True)

        p_ci = _as_map(_nested(stats_audit, "paired_inst_minus_base_noncomm", "d75_ridge_probe_acc"))
        dp_val = _to_float(p_ci.get("point_estimate"))
        dp_lo = _to_float(p_ci.get("ci_low"))
        dp_hi = _to_float(p_ci.get("ci_high"))
        band_txt = _clean_text_zero(
            f"Delta Probe (Inst-Base):\n"
            f"  {_fmt_num(dp_val, 4, signed=True)}\n"
            f"  CI: [{_fmt_num(dp_lo, 3)}, {_fmt_num(dp_hi, 3)}]\n"
            f"  Pure H1/H2: |d| <= 0.05\n"
            f"  Branch D  : d > +0.05"
        )
        ax_pr.text(
            0.97,
            0.96,
            band_txt,
            transform=ax_pr.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            family="monospace",
            color=_OI_DARK,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fefce8", "edgecolor": _OI_ORANGE, "linewidth": 0.8},
        )

    # ---- Panel C: Separated 12-Scenario Chat-Template Control (Branch E) ----
    if not chat_ctrl.get("available"):
        _draw_placeholder(
            ax_ch,
            "(C) Separated Chat-Template Control (Branch E)",
            "Chat-template sensitivity control shards not present",
        )
    else:
        metrics_c = [
            (
                "Native\nAcc",
                _nested_float(chat_ctrl, "raw_base_native_acc", "mean"),
                _nested_float(chat_ctrl, "chat_instruct_native_acc", "mean"),
            ),
            (
                "Oracle k=8\nTRUE_PUSH",
                _nested_float(chat_ctrl, "raw_base_oracle_k8_tp", "mean"),
                _nested_float(chat_ctrl, "chat_instruct_oracle_k8_tp", "mean"),
            ),
            (
                "SSM->Inst\nTRUE_PUSH",
                _nested_float(steered, "mode_a", "noncommutative", "tf_base", "ssm_base", "target_shard", "cross_arch_transfer", "true_push"),
                _nested_float(chat_ctrl, "chat_instruct_ssm_xarch_tp", "mean"),
            ),
        ]
        xc = np.arange(len(metrics_c), dtype=np.float64)
        w = 0.35
        raw_v = [m[1] if m[1] is not None else 0.0 for m in metrics_c]
        chat_v = [m[2] if m[2] is not None else 0.0 for m in metrics_c]
        b_raw = ax_ch.bar(xc - w / 2.0, raw_v, width=w, color=_OI_SLATE, edgecolor="#0f172a", linewidth=0.55, label="Raw Base", zorder=3)
        b_cht = ax_ch.bar(xc + w / 2.0, chat_v, width=w, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.55, label="Chat Instruct", zorder=3)
        all_cv = raw_v + chat_v + [0.0]
        clo, chi = min(all_cv), max(all_cv)
        csp = max(chi - clo, 0.3)
        for bar, rv in list(zip(b_raw, raw_v)) + list(zip(b_cht, chat_v)):
            neg = rv < 0.0
            ax_ch.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + (-0.03 * csp if neg else 0.025 * csp),
                _fmt_num(rv, 2, signed=True),
                ha="center",
                va="top" if neg else "bottom",
                fontsize=6.6,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_ch.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_ch.set_ylim(clo - (0.16 * csp if clo < 0 else 0.06), chi + 0.32 * csp)
        ax_ch.set_xticks(xc)
        ax_ch.set_xticklabels([m[0] for m in metrics_c], fontsize=7.6, fontweight="bold")
        ax_ch.set_ylabel("Metric Value", fontsize=9.0, fontweight="bold")
        ax_ch.set_title("(C) Chat-Template Control (12-Scenario Subset)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_ch.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_ch.spines["top"].set_visible(False)
        ax_ch.spines["right"].set_visible(False)
        ax_ch.legend(loc="upper left", fontsize=7.0, frameon=True)

    fig.suptitle(
        _clean_text_zero(
            f"exp17e Double Dissociation, Passive Probe Invariance & Chat-Template Control  |  Branch: {branch}  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=11.8,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: k-DOF Sensitivity, Alpha Sweep, & Passive s2s Rollout Slices
# ---------------------------------------------------------------------------


def plot_exp17e_k_dof_alpha_sweep_and_rollout(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot k in {4, 8, 16} sensitivity, alpha sweep, and passive s2s rollout slices."""
    out = _ensure_parent(output_path)
    steered = _as_map(summary.get("steered_metrics"))
    probe_roll = _as_map(summary.get("probe_and_rollout"))
    _, verdict, branch, n_pass, n_tot = _get_gate_bundle(summary)

    fig = plt.figure(figsize=(18.0, 8.4), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.15], wspace=0.25)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.0, 1.0], hspace=0.36)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.0, 1.0], hspace=0.36)

    ax_k = fig.add_subplot(gs_left[0])
    ax_alp = fig.add_subplot(gs_left[1])
    ax_r1 = fig.add_subplot(gs_right[0])
    ax_r2 = fig.add_subplot(gs_right[1])
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.055, right=0.98)

    # ---- Top-Left (A): k in {4, 8, 16} DOF Sensitivity ----
    k_abl = _as_map(_nested(steered, "k_ablation", "noncommutative", "tf_instruct"))
    if not k_abl:
        k_abl = _as_map(_nested(steered, "k_ablation", "all", "all_targets"))
    ks_avail = sorted((k for k in k_abl.keys()), key=lambda x: int(x) if str(x).isdigit() else 999)
    if not ks_avail:
        _draw_placeholder(ax_k, "(A) Stalk Dimension k in {4, 8, 16} Sensitivity", "No k_ablation metrics available")
    else:
        xk = np.arange(len(ks_avail), dtype=np.float64)
        series_k = [
            ("Oracle Subspace", "oracle_subspace", _OI_GREEN, "s"),
            ("Self Sheaf", "self_sheaf", _OI_BLUE, "o"),
            ("SSM->Inst XArch", "ssm_xarch", _OI_SKY, "^"),
            ("TFBase->Inst XArch", "tf_xarch", _OI_PURPLE, "D"),
        ]
        for lbl, skey, col, mrk in series_k:
            ys = [_nested_float(k_abl, kv, skey, "true_push") for kv in ks_avail]
            pts = [(x, y) for x, y in zip(xk, ys) if y is not None]
            if pts:
                ax_k.plot([p[0] for p in pts], [p[1] for p in pts], marker=mrk, linewidth=2.0, markersize=6, color=col, label=lbl)
        ax_k.axhline(0.0, color=_OI_SLATE, linestyle="--", linewidth=0.9)
        ax_k.set_xticks(xk)
        ax_k.set_xticklabels([f"k={kv}" for kv in ks_avail], fontsize=8.5, fontweight="bold")
        ax_k.set_ylabel("TRUE_PUSH (nats)", fontsize=9.0, fontweight="bold")
        ax_k.set_title("(A) Stalk Dimension k in {4, 8, 16} Sensitivity (Non-Comm)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_k.grid(True, linestyle="--", alpha=0.32)
        ax_k.spines["top"].set_visible(False)
        ax_k.spines["right"].set_visible(False)
        ax_k.legend(loc="best", fontsize=7.0, frameon=True)

    # ---- Bottom-Left (B): Alpha Dose-Response Sweep ----
    sweep_map = _as_map(_nested(steered, "alpha_sweep", "noncommutative", "tf_instruct_ssm_donor", "target_shard"))
    if not sweep_map:
        sweep_map = _as_map(_nested(steered, "alpha_sweep", "all", "all_targets_all_donors", "target_shard"))

    sweep_conds = [
        ("Self Sheaf", "self_sheaf", _OI_BLUE, "o", "-"),
        ("SSM->Inst XArch", "cross_arch_transfer", _OI_SKY, "^", "-"),
        ("Pure Zero-Out", "pure_zero_out", _OI_ORANGE, "s", "--"),
        ("Haar Gauge Null", "haar_random_gauge_null", _OI_PURPLE, "D", ":"),
        ("Rewired Null", "rewired_action_null", _OI_VERMILION, "x", "--"),
    ]
    base_0_tp = _nested_float(sweep_map, "no_intervention", "0p0", "true_push")
    plotted_sweep = False
    for lbl, ckey, col, mrk, ls in sweep_conds:
        cmap = _as_map(sweep_map.get(ckey))
        pts = []
        if base_0_tp is not None:
            pts.append((0.0, base_0_tp))
        for tag, raw in cmap.items():
            av = _parse_alpha_tag(str(tag))
            tpv = _nested_float(raw, "true_push")
            if av is not None and tpv is not None:
                pts.append((av, tpv))
        pts.sort(key=lambda p: p[0])
        if len(pts) >= 2:
            ax_alp.plot([p[0] for p in pts], [p[1] for p in pts], marker=mrk, linestyle=ls, linewidth=2.0, markersize=5.5, color=col, label=lbl)
            plotted_sweep = True

    if not plotted_sweep:
        _draw_placeholder(ax_alp, "(B) Alpha Dose-Response Sweep", "No alpha_sweep curves available")
    else:
        ax_alp.axhline(0.0, color=_OI_SLATE, linewidth=0.9)
        ax_alp.set_xlabel("Steering Scale alpha", fontsize=8.8, fontweight="bold")
        ax_alp.set_ylabel("TRUE_PUSH (nats)", fontsize=9.0, fontweight="bold")
        ax_alp.set_title("(B) Alpha Sweep (Non-Comm SSM->Instruct)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_alp.grid(True, linestyle="--", alpha=0.32)
        ax_alp.spines["top"].set_visible(False)
        ax_alp.spines["right"].set_visible(False)
        ax_alp.legend(loc="best", fontsize=6.9, frameon=True)

    # ---- Right (C & D): Passive s2s Rollout Slices (1-step & non_returning_2step) ----
    role_roll = _as_map(_nested(probe_roll, "rollout_summary_by_arm_and_role", "noncommutative", "tf_instruct"))
    if not role_roll:
        role_roll = _as_map(_nested(probe_roll, "rollout_summary_by_arm_and_role", "all", "all_targets"))

    slices_order = ("all_s2s_edges", "flip_only", "unknown_dst_only", "flip_and_unknown_dst")
    slice_labels = ("All s2s", "Flip Only", "Unknown Dst", "Flip & Unk")
    roll_conds = [
        ("Self Sheaf", "self_sheaf__decode_acc", _OI_BLUE),
        ("XArch Transfer", "cross_arch_transfer__decode_acc", _OI_SKY),
        ("Rewired Null", "rewired_action_null__decode_acc", _OI_VERMILION),
        ("Identity", "identity__decode_acc", _OI_SLATE),
    ]

    for ax_cur, st_key, st_title in (
        (ax_r1, "s2s_1step", "(C) Passive s2s 1-Step Rollout Slices (Decode Acc)"),
        (ax_r2, "s2s_2step_non_returning", "(D) Passive s2s 2-Step Non-Returning Rollout Slices"),
    ):
        st_map = _as_map(role_roll.get(st_key))
        has_any = any(
            _nested_float(st_map, sl, mk, "mean") is not None
            for sl in slices_order
            for _, mk, _ in roll_conds
        )
        if not has_any:
            _draw_placeholder(ax_cur, st_title, f"No passive {st_key} slice metrics available")
            continue
        xs = np.arange(len(slices_order), dtype=np.float64)
        bw = 0.19
        offsets = np.linspace(-1.5 * bw, 1.5 * bw, len(roll_conds))
        for (lbl, mk, col), off in zip(roll_conds, offsets):
            vals = [_nested_float(st_map, sl, mk, "mean") or 0.0 for sl in slices_order]
            bars = ax_cur.bar(xs + off, vals, width=bw, color=col, edgecolor="#0f172a", linewidth=0.5, label=lbl, zorder=3)
            for bar, rv in zip(bars, vals):
                ax_cur.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rv + 0.018,
                    _fmt_num(rv, 2),
                    ha="center",
                    va="bottom",
                    fontsize=5.9,
                    fontweight="bold",
                    color=_OI_DARK,
                )
        ax_cur.set_ylim(0.0, 1.18)
        ax_cur.set_xticks(xs)
        ax_cur.set_xticklabels(slice_labels, fontsize=7.8, fontweight="bold")
        ax_cur.set_ylabel("Rollout Decode Acc", fontsize=8.8, fontweight="bold")
        ax_cur.set_title(st_title, fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_cur.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_cur.spines["top"].set_visible(False)
        ax_cur.spines["right"].set_visible(False)
        ax_cur.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True)

    fig.suptitle(
        _clean_text_zero(
            f"exp17e k-DOF Sensitivity, Alpha Sweep & Passive s2s Rollout Slices  |  Branch: {branch}  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: LOSO Influence, K=5 O(8) DOF & Hook Hygiene, Gates & Scorecard
# ---------------------------------------------------------------------------


def plot_exp17e_loso_hygiene_and_gates(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot LOSO influence, K=5 O(8) DOF support + hook fidelity, and E17E-G1..G5 gates."""
    out = _ensure_parent(output_path)
    hyg = _as_map(summary.get("hygiene"))
    stats_audit = _as_map(summary.get("stats_audit"))
    gates_map, verdict, branch, n_pass, n_tot = _get_gate_bundle(summary)
    dom_thresh = _to_float(_nested(summary, "config", "dominance_threshold"), 0.25) or 0.25

    fig = plt.figure(figsize=(18.0, 8.4), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.15], wspace=0.25)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.05, 1.0], hspace=0.38)
    ax_loso = fig.add_subplot(gs_left[0])
    ax_hyg = fig.add_subplot(gs_left[1])
    ax_gates = fig.add_subplot(outer[1])
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.055, right=0.98)

    # ---- Top-Left (A): Per-scenario LOSO rel_delta vs 0.25 threshold ----
    loso_tp = _as_map(_nested(stats_audit, "loso_sensitivity_noncomm", "inst_minus_base_ssm_xarch_true_push"))
    if not loso_tp.get("available"):
        loso_tp = _as_map(_nested(stats_audit, "loso_sensitivity_noncomm", "inst_minus_base_self_sheaf_true_push"))
    per_item = _as_map(loso_tp.get("per_item"))
    if not loso_tp.get("available") or not per_item:
        _draw_placeholder(ax_loso, "(A) LOSO Scenario Influence (Non-Comm)", "LOSO sensitivity requires >= 2 Non-Comm scenarios")
    else:
        items_sorted = sorted(
            per_item.items(),
            key=lambda kv: _to_float(_as_map(kv[1]).get("rel_delta"), 0.0) or 0.0,
            reverse=True,
        )[:16]
        sids = [k for k, _ in items_sorted]
        rels = [_to_float(_as_map(v).get("rel_delta"), 0.0) or 0.0 for _, v in items_sorted]
        flips = [bool(_as_map(v).get("sign_flipped", False)) for _, v in items_sorted]
        cols = [_OI_VERMILION if (r >= dom_thresh or fl) else _OI_BLUE for r, fl in zip(rels, flips)]
        xl = np.arange(len(sids), dtype=np.float64)
        ax_loso.bar(xl, rels, width=0.62, color=cols, edgecolor="#0f172a", linewidth=0.55, zorder=3)
        ax_loso.axhline(dom_thresh, color=_OI_VERMILION, linestyle="--", linewidth=1.3, label=f"Dominance threshold ({_fmt_num(dom_thresh, 2)})")
        ax_loso.set_ylim(0.0, max(dom_thresh * 1.4, max(rels, default=0.1) * 1.25))
        ax_loso.set_xticks(xl)
        ax_loso.set_xticklabels([_short_label(s, 14) for s in sids], rotation=32, ha="right", fontsize=6.4, fontweight="bold")
        ax_loso.set_ylabel("LOSO |rel_delta|", fontsize=8.8, fontweight="bold")
        ax_loso.set_title("(A) Leave-One-Scenario-Out Influence (Non-Comm)", fontsize=10.0, fontweight="bold", pad=8, color=_OI_DARK)
        ax_loso.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_loso.spines["top"].set_visible(False)
        ax_loso.spines["right"].set_visible(False)
        ax_loso.legend(loc="upper right", fontsize=7.0, frameon=True)

    # ---- Bottom-Left (B): K=5 O(8) DOF Support & Hook Fidelity Telemetry ----
    min_fe = _to_float(hyg.get("min_fold_edges_per_action"))
    min_sr = _to_float(hyg.get("min_o8_support_ratio"))
    max_hd = _to_float(hyg.get("max_hook_logit_abs_diff"))
    min_cos = _to_float(hyg.get("min_shard_cosine"))
    min_bs = _to_int(hyg.get("min_base_states"))
    max_ent = _to_float(hyg.get("max_entropy_shift_abs"))

    hyg_metrics = [
        ("Min Fold Edges/Act", min_fe, 140.0, "ge"),
        ("Min O(8) Support x", min_sr, 5.0, "ge"),
        ("Min Base States", float(min_bs) if min_bs is not None else None, 256.0, "ge"),
        ("Min Shard Cosine", min_cos, 0.999, "ge"),
        ("Max Hook Logit Diff", max_hd, 0.01, "le"),
        ("Max |dEntropy|", max_ent, 1.50, "le"),
    ]
    if all(m[1] is None for m in hyg_metrics):
        _draw_placeholder(ax_hyg, "(B) K=5 DOF Support & Hook Fidelity", "No hygiene telemetry available")
    else:
        ax_hyg.axis("off")
        ax_hyg.set_title("(B) K=5 O(8) DOF Support & Hook Fidelity Telemetry", fontsize=10.0, fontweight="bold", pad=6, color=_OI_DARK)
        y_pos = 0.88
        for lbl, val, thr, op in hyg_metrics:
            ok = (val is not None) and ((val >= thr) if op == "ge" else (val <= thr))
            col = _OI_GREEN if ok else (_OI_SLATE if val is None else _OI_VERMILION)
            status = "PASS" if ok else ("N/A" if val is None else "FAIL")
            val_s = _fmt_sci_or_num(val, 4)
            thr_s = f"{'>=' if op == 'ge' else '<='} {_fmt_sci_or_num(thr, 3)}"
            ax_hyg.text(0.03, y_pos, lbl, fontsize=8.4, fontweight="bold", color=_OI_DARK, va="center", transform=ax_hyg.transAxes)
            ax_hyg.text(0.52, y_pos, val_s, fontsize=8.4, family="monospace", color=_OI_DARK, va="center", transform=ax_hyg.transAxes)
            ax_hyg.text(0.72, y_pos, thr_s, fontsize=7.8, family="monospace", color=_OI_SLATE, va="center", transform=ax_hyg.transAxes)
            ax_hyg.text(
                0.95,
                y_pos,
                status,
                fontsize=7.8,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                transform=ax_hyg.transAxes,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": col, "edgecolor": "none"},
            )
            y_pos -= 0.145

    # ---- Right (C): E17E-G1..G5 Gate & Branch A..E Scorecard ----
    ax_gates.axis("off")
    ax_gates.set_title("(C) Pre-Registered E17E-G1..G5 Gates & Branch Scorecard", fontsize=10.2, fontweight="bold", pad=8, color=_OI_DARK)

    v_col = _verdict_color(verdict)
    ax_gates.add_patch(
        mpatches.FancyBboxPatch(
            (0.02, 0.87),
            0.96,
            0.11,
            boxstyle="round,pad=0.015",
            facecolor="#f8fafc",
            edgecolor=v_col,
            linewidth=2.0,
            transform=ax_gates.transAxes,
        )
    )
    ax_gates.text(
        0.50,
        0.935,
        _clean_text_zero(f"VERDICT: {verdict}   |   BRANCH: {branch}   |   GATES: {n_pass}/{n_tot}"),
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=v_col,
        transform=ax_gates.transAxes,
    )

    if not gates_map:
        ax_gates.text(0.50, 0.45, "No gate evaluation records found in summary.json.", ha="center", va="center", fontsize=9.0, color=_OI_SLATE, transform=ax_gates.transAxes)
    else:
        y_g = 0.78
        for gkey in sorted(gates_map.keys()):
            g_entry = _as_map(gates_map[gkey])
            gname = str(g_entry.get("name", ""))
            gpassed = g_entry.get("passed")
            checks = _as_map(g_entry.get("checks"))
            n_ok = sum(1 for v in checks.values() if v is True)
            obs = _as_map(g_entry.get("observed"))
            obs_str = ", ".join(f"{k}={_fmt_sci_or_num(v, 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else v}" for k, v in list(obs.items())[:3])
            pcol = _OI_GREEN if gpassed is True else (_OI_VERMILION if gpassed is False else _OI_SLATE)
            plbl = "PASS" if gpassed is True else ("FAIL" if gpassed is False else "N/A")

            ax_gates.add_patch(
                mpatches.FancyBboxPatch(
                    (0.02, y_g - 0.085),
                    0.96,
                    0.115,
                    boxstyle="round,pad=0.01",
                    facecolor="#ffffff",
                    edgecolor="#cbd5e1",
                    linewidth=0.9,
                    transform=ax_gates.transAxes,
                )
            )
            ax_gates.text(0.04, y_g + 0.005, f"{gkey}: {_short_label(gname, 56)}", fontsize=8.1, fontweight="bold", color=_OI_DARK, va="center", transform=ax_gates.transAxes)
            ax_gates.text(0.04, y_g - 0.045, _clean_text_zero(f"checks={n_ok}/{len(checks)} | {obs_str}"), fontsize=7.0, family="monospace", color="#475569", va="center", transform=ax_gates.transAxes)
            ax_gates.text(
                0.93,
                y_g - 0.02,
                plbl,
                fontsize=8.0,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                transform=ax_gates.transAxes,
                bbox={"boxstyle": "round,pad=0.26", "facecolor": pcol, "edgecolor": "none"},
            )
            y_g -= 0.145

        perm_aud = _as_map(stats_audit.get("permutation_floor_multiplicity"))
        p_floor = _to_float(perm_aud.get("permutation_floor"))
        n_holm = _to_int(perm_aud.get("n_sig_holm"))
        n_bh = _to_int(perm_aud.get("n_sig_bh_fdr"))
        n_tests = _to_int(perm_aud.get("n_tests"))
        ax_gates.text(
            0.03,
            0.04,
            _clean_text_zero(
                f"Permutation Floor: {_fmt_sci_or_num(p_floor, 4)}  |  Holm-Bonferroni Sig: {n_holm}/{n_tests}  |  BH-FDR Sig: {n_bh}/{n_tests}"
            ),
            fontsize=7.6,
            family="monospace",
            color=_OI_DARK,
            transform=ax_gates.transAxes,
        )

    fig.suptitle(
        _clean_text_zero(
            f"exp17e LOSO Sensitivity, O(8) DOF Hygiene & Pre-Registered Gate Scorecard  |  Verdict: {verdict}"
        ),
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Standalone Base64 HTML Report Builder
# ---------------------------------------------------------------------------


def render_exp17e_confirmatory_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, str | Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained base64-embedded HTML report from ``summary.json``."""
    out = _ensure_parent(output_path)
    gates_map, verdict, branch, n_pass, n_tot = _get_gate_bundle(summary)
    hyg = _as_map(summary.get("hygiene"))
    steered = _as_map(summary.get("steered_metrics"))
    stats_audit = _as_map(summary.get("stats_audit"))
    branch_cls = _as_map(summary.get("branch_classification"))
    chat_ctrl = _as_map(summary.get("chat_template_control"))
    warnings = _as_list(summary.get("warnings"))

    nc_inst_ssm = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "ssm_base", "target_shard"))
    nc_inst_tf = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "tf_base", "target_shard"))
    nc_inst_all = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "all_donors", "target_shard"))

    kpi_cards = [
        ("Confirmatory Verdict", _verdict_badge_html(verdict), f"Branch: {html.escape(branch)} | Gates: {n_pass}/{n_tot}"),
        (
            "SSM-Base -> Instruct (Non-Comm)",
            _fmt_num(_nested_float(nc_inst_ssm, "cross_arch_transfer", "true_push"), 4, signed=True),
            f"MF={_fmt_num(_nested_float(nc_inst_ssm, 'cross_arch_transfer', 'margin_flip'), 3, signed=True)} | ddof=1={_fmt_num(_nested_float(nc_inst_ssm, 'cross_arch_transfer', 'sample_std_unbiased', 'true_push'), 3)}",
        ),
        (
            "TF-Base -> Instruct (Non-Comm)",
            _fmt_num(_nested_float(nc_inst_tf, "cross_arch_transfer", "true_push"), 4, signed=True),
            f"MF={_fmt_num(_nested_float(nc_inst_tf, 'cross_arch_transfer', 'margin_flip'), 3, signed=True)}",
        ),
        (
            "Instruct Self-Sheaf (Non-Comm)",
            _fmt_num(_nested_float(nc_inst_all, "self_sheaf", "true_push"), 4, signed=True),
            f"MF={_fmt_num(_nested_float(nc_inst_all, 'self_sheaf', 'margin_flip'), 3, signed=True)}",
        ),
        (
            "Delta Probe (Inst - Base)",
            _fmt_num(_nested_float(stats_audit, "paired_inst_minus_base_noncomm", "d75_ridge_probe_acc", "point_estimate"), 4, signed=True),
            f"95% CI: [{_fmt_num(_nested_float(stats_audit, 'paired_inst_minus_base_noncomm', 'd75_ridge_probe_acc', 'ci_low'), 3)}, {_fmt_num(_nested_float(stats_audit, 'paired_inst_minus_base_noncomm', 'd75_ridge_probe_acc', 'ci_high'), 3)}]",
        ),
        (
            "Hygiene & O(8) DOF",
            f"{_fmt(hyg.get('min_fold_edges_per_action'))} edges/act",
            f"Support={_fmt_num(hyg.get('min_o8_support_ratio'), 2)}x | Cos={_fmt_num(hyg.get('min_shard_cosine'), 4)}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{sub}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    gate_rows: list[str] = []
    for gk in sorted(gates_map.keys()):
        ge = _as_map(gates_map[gk])
        checks = _as_map(ge.get("checks"))
        n_ok = sum(1 for v in checks.values() if v is True)
        failed = [k for k, v in sorted(checks.items()) if v is not True]
        gate_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(gk))}</code></td>"
            f"<td>{html.escape(str(ge.get('name', '')))}</td>"
            f"<td>{_badge_html(ge.get('passed'))}</td>"
            f"<td>{n_ok}/{len(checks)}</td>"
            f"<td><code>{html.escape(', '.join(failed) if failed else '—')}</code></td>"
            "</tr>"
        )

    # 12-control summary table (Non-Comm TF-Instruct SSM-donor target_shard vs pair_weighted)
    nc_inst_pw = _as_map(_nested(steered, "mode_a", "noncommutative", "tf_instruct", "ssm_base", "pair_weighted"))
    cond_rows: list[str] = []
    all_conds = sorted(set(nc_inst_ssm.keys()) | set(nc_inst_pw.keys()))
    for ck in all_conds:
        ts_m = _as_map(nc_inst_ssm.get(ck))
        pw_m = _as_map(nc_inst_pw.get(ck))
        cond_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(ck))}</code></td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'true_push'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'sample_std_unbiased', 'true_push'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'std_ddof0', 'true_push'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(pw_m, 'true_push'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'flip_target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(ts_m, 'entropy_shift_abs'), 4)}</td>"
            "</tr>"
        )

    # Multiplicity & AUROC table
    perm_aud = _as_map(stats_audit.get("permutation_floor_multiplicity"))
    raw_p = _as_map(perm_aud.get("raw_p_values"))
    holm_p = _as_map(perm_aud.get("p_holm"))
    bh_p = _as_map(perm_aud.get("p_bh_fdr"))
    mult_rows: list[str] = []
    for tk in sorted(raw_p.keys()):
        mult_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(tk))}</code></td>"
            f"<td>{_fmt_sci_or_num(raw_p.get(tk), 4)}</td>"
            f"<td>{_fmt_sci_or_num(holm_p.get(tk), 4)}</td>"
            f"<td>{_fmt_sci_or_num(bh_p.get(tk), 4)}</td>"
            "</tr>"
        )

    fig_specs = [
        ("01_base_vs_instruct_readout_and_controls", "Figure 1 — Base vs Instruct Readout Opening & 12-Control Audit"),
        ("02_double_dissociation_and_probe_invariance", "Figure 2 — 3-Way Double Dissociation, Probe Invariance & Chat-Template Control"),
        ("03_k_dof_alpha_sweep_and_rollout", "Figure 3 — k-DOF Sensitivity, Alpha Sweep & Passive s2s Rollout Slices"),
        ("04_loso_hygiene_and_gates", "Figure 4 — LOSO Sensitivity, K=5 O(8) DOF Support & Pre-Registered Gate Scorecard"),
    ]
    fig_blocks: list[str] = []
    for key, caption in fig_specs:
        raw_p_fig = figure_paths.get(key)
        if raw_p_fig is None:
            continue
        fp = Path(raw_p_fig)
        if not fp.is_file():
            continue
        b64 = _encode_png_base64(fp)
        fig_blocks.append(
            f'<section class="card"><h2>{html.escape(caption)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" /></section>'
        )

    warn_lis = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings) or "<li>No warnings flagged.</li>"
    schema_ver = html.escape(str(summary.get("schema_version") or "N/A"))
    mode_str = html.escape(str(summary.get("mode") or "N/A"))
    rt_str = _fmt_num(summary.get("runtime_sec"), 2)
    rationale = html.escape(str(branch_cls.get("rationale") or "N/A"))
    _ = _fmt_pm

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — exp17e Confirmatory Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; line-height: 1.48; }}
  .wrap {{ max-width: 1500px; margin: 0 auto; padding: 24px; }}
  header {{ background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; color: #f8fafc; padding: 22px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #94a3b8; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #f8fafc; margin-bottom: 4px; }}
  .kpi-sub {{ font-size: 11.5px; color: #cbd5e1; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #f8fafc; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #e2e8f0; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #172033; }}
  code {{ color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #14532d; color: #86efac; border: 1px solid #22c55e; }}
  .badge.warn {{ background: #78350f; color: #fde68a; border: 1px solid #f59e0b; }}
  .badge.fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
  .badge.info {{ background: #1e3a8a; color: #93c5fd; border: 1px solid #3b82f6; }}
  .table-wrap {{ overflow-x: auto; }}
  img {{ width: 100%; height: auto; border: 1px solid #334155; border-radius: 6px; background: #ffffff; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — exp17e Confirmatory Base-vs-Instruct Steering &amp; Double Dissociation Report</h1>
    <div class="meta">Schema: {schema_ver} | Mode: {mode_str} | Runtime: {rt_str} s | Chat Control: {html.escape(str(bool(chat_ctrl.get('available'))))}</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Branch Classification &amp; Pre-Registered Gates (E17E-G1..G5)</h2>
    <p><strong>{html.escape(str(branch_cls.get('label') or branch))}:</strong> {rationale}</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Gate</th><th>Name</th><th>Status</th><th>Checks</th><th>Failed Checks</th></tr></thead>
      <tbody>{"".join(gate_rows) or '<tr><td colspan="5">No gate payload present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Diagnostics &amp; Warnings</h2>
    <ul>{warn_lis}</ul>
  </section>

  {"".join(fig_blocks)}

  <section class="card">
    <h2>Non-Commutative TF-Instruct Causal Steering (target_shard vs pair_weighted, ddof=1 &amp; ddof=0)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Condition</th><th>TRUE_PUSH (shard)</th><th>ddof=1 std</th><th>ddof=0 std</th><th>TRUE_PUSH (pair)</th><th>Margin-Flip</th><th>Flip Acc</th><th>|dEntropy|</th></tr></thead>
      <tbody>{"".join(cond_rows) or '<tr><td colspan="8">No steered metrics present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Permutation-Floor Multiplicity Audit (Holm-Bonferroni &amp; BH-FDR)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Hypothesis Test</th><th>Raw Permutation p</th><th>p_holm</th><th>p_bh_fdr</th></tr></thead>
      <tbody>{"".join(mult_rows) or '<tr><td colspan="4">No multiplicity tests present.</td></tr>'}</tbody>
    </table></div>
  </section>
</div>
</body>
</html>
"""
    html_doc = _clean_text_zero(html_doc)
    out.write_text(html_doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Bundle Renderer & Read-Only CLI
# ---------------------------------------------------------------------------


def render_all_exp17e_confirmatory_artifacts(
    summary: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Render all 4 PNG figures and standalone ``report.html`` from a summary dict or path."""
    if isinstance(summary, (str, Path)):
        s_path = Path(summary)
        if not s_path.is_file():
            raise FileNotFoundError(f"summary.json not found: {s_path}")
        summary_data = json.loads(s_path.read_text(encoding="utf-8"))
        if not isinstance(summary_data, Mapping):
            raise ValueError(
                f"summary.json root must be a JSON object, got {type(summary_data).__name__}."
            )
    elif isinstance(summary, Mapping):
        summary_data = summary
    else:
        raise ValueError(
            f"summary must be a Mapping or path to summary.json, got {type(summary).__name__}."
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    figure_paths: dict[str, Path] = {
        "01_base_vs_instruct_readout_and_controls": plot_exp17e_base_vs_instruct_readout_and_controls(
            summary_data, target_dir / "01_base_vs_instruct_readout_and_controls.png"
        ),
        "02_double_dissociation_and_probe_invariance": plot_exp17e_double_dissociation_and_probe_invariance(
            summary_data, target_dir / "02_double_dissociation_and_probe_invariance.png"
        ),
        "03_k_dof_alpha_sweep_and_rollout": plot_exp17e_k_dof_alpha_sweep_and_rollout(
            summary_data, target_dir / "03_k_dof_alpha_sweep_and_rollout.png"
        ),
        "04_loso_hygiene_and_gates": plot_exp17e_loso_hygiene_and_gates(
            summary_data, target_dir / "04_loso_hygiene_and_gates.png"
        ),
    }
    report_path = render_exp17e_confirmatory_html_report(
        summary_data, figure_paths, target_dir / "report.html"
    )
    return {**figure_paths, "report_html": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp17e summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_json",
        type=Path,
        required=True,
        help="Path to existing exp17e summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Directory to write 4 PNGs and report.html.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (never modifies summary.json or steering shards).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only exp17e confirmatory visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_exp17e_confirmatory_artifacts(args.summary_json, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_exp17e_base_vs_instruct_readout_and_controls",
    "plot_exp17e_double_dissociation_and_probe_invariance",
    "plot_exp17e_k_dof_alpha_sweep_and_rollout",
    "plot_exp17e_loso_hygiene_and_gates",
    "render_all_exp17e_confirmatory_artifacts",
    "render_exp17e_confirmatory_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
