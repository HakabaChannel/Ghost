"""Batch 3B-C: 6-World Harmonic Anchored LoRA-WD & 2-Stage Rocket visualization & HTML report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports full ``exp16_6world_lora_wd.v1`` summaries as well as minimal/legacy
payloads gracefully (R-7).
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

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from ghost.viz._common import (
    _encode_png_base64,
    _ensure_parent,
    _fmt,
    _fmt_num,
    _fmt_pm,
    _normalize_zero,
)

# Colorblind-friendly palette (Okabe-Ito)
_OI_BLUE = "#0072B2"
_OI_SKY = "#56B4E9"
_OI_VERMILION = "#D55E00"
_OI_ORANGE = "#E69F00"
_OI_GREEN = "#009E73"
_OI_PURPLE = "#CC79A7"
_OI_SLATE = "#64748b"
_OI_DARK = "#1e293b"

_DEFAULT_UNIVERSE_ORDER: tuple[str, ...] = (
    "pendulum",
    "lorenz",
    "maze",
    "modular",
    "dyck",
    "group",
)

_CONDITION_ORDER: tuple[str, ...] = (
    "random_init",
    "matched",
    "swapped",
    "rewired_deg",
    "rewired_er",
    "supervised_oracle",
)

_CONDITION_LABELS: dict[str, str] = {
    "random_init": "Rand",
    "matched": "Match",
    "swapped": "Swap",
    "rewired_deg": "RwDeg",
    "rewired_er": "RwER",
    "supervised_oracle": "Oracle",
}

_CONDITION_COLORS: dict[str, str] = {
    "random_init": _OI_SLATE,
    "matched": _OI_BLUE,
    "swapped": _OI_PURPLE,
    "rewired_deg": _OI_ORANGE,
    "rewired_er": _OI_VERMILION,
    "supervised_oracle": _OI_GREEN,
}

_INIT_ORDER: tuple[str, ...] = (
    "reflow_4step_matched",
    "reflow_1step_matched",
    "matched_l2_random",
    "rewired_deg",
    "zero_init",
)

_INIT_STYLES: dict[str, dict[str, Any]] = {
    "reflow_4step_matched": {
        "label": "Reflow-4 Matched",
        "color": _OI_BLUE,
        "linestyle": "-",
        "marker": "o",
        "linewidth": 2.2,
        "zorder": 5,
    },
    "reflow_1step_matched": {
        "label": "Reflow-1 Matched",
        "color": _OI_GREEN,
        "linestyle": "-",
        "marker": "s",
        "linewidth": 1.9,
        "zorder": 4,
    },
    "matched_l2_random": {
        "label": "Matched-L2 Random",
        "color": _OI_ORANGE,
        "linestyle": "--",
        "marker": "^",
        "linewidth": 1.6,
        "zorder": 3,
    },
    "rewired_deg": {
        "label": "Rewired-Deg",
        "color": _OI_VERMILION,
        "linestyle": "-.",
        "marker": "v",
        "linewidth": 1.6,
        "zorder": 3,
    },
    "zero_init": {
        "label": "Zero Init",
        "color": _OI_SLATE,
        "linestyle": ":",
        "marker": "x",
        "linewidth": 1.5,
        "zorder": 2,
    },
}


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


def _ordered_universes(*mappings: Mapping[str, Any]) -> list[str]:
    """Return universe names prioritizing default 6W order, then extra names sorted."""
    found: set[str] = set()
    for m in mappings:
        for k in m.keys():
            found.add(str(k))
    ordered = [u for u in _DEFAULT_UNIVERSE_ORDER if u in found]
    extras = sorted(u for u in found if u not in _DEFAULT_UNIVERSE_ORDER)
    return ordered + extras


def _disp_universe(name: str) -> str:
    return name.replace("_", " ").title() if name in _DEFAULT_UNIVERSE_ORDER else name


def _gate_status(entry: Any) -> str:
    if isinstance(entry, Mapping):
        return str(entry.get("status", "N/A")).upper()
    if entry is None:
        return "N/A"
    return str(entry).upper()


def _status_badge(status: Any) -> str:
    s = _gate_status(status)
    esc = html.escape(s)
    if s == "PASS":
        return f'<span class="badge pass">{esc}</span>'
    if s == "FAIL":
        return f'<span class="badge fail">{esc}</span>'
    if s == "PARTIAL":
        return f'<span class="badge partial">{esc}</span>'
    return f'<span class="badge info">{esc}</span>'


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.0,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def _extract_corpus_direct_probe(
    entry: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None, float | None]:
    dm = _to_float(entry.get("mean_direct_metric"))
    ds = _to_float(entry.get("std_direct_metric"))
    pm = _to_float(entry.get("mean_probe_metric"))
    ps = _to_float(entry.get("std_probe_metric"))
    if dm is None:
        for k, sk in (
            ("mean_val_r2", "std_val_r2"),
            ("mean_val_acc", "std_val_acc"),
            ("mean_exact_match", "std_exact_match"),
        ):
            if entry.get(k) is not None:
                dm = _to_float(entry.get(k))
                ds = _to_float(entry.get(sk))
                break
    if pm is None:
        for k, sk in (
            ("mean_probe_r2", "std_probe_r2"),
            ("mean_probe_acc", "std_probe_acc"),
            ("mean_probe_exact_match", "std_probe_exact_match"),
        ):
            if entry.get(k) is not None:
                pm = _to_float(entry.get(k))
                ps = _to_float(entry.get(sk))
                break
    return dm, ds, pm, ps


def _get_stage3_rocket(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    s3 = _as_map(summary.get("stage3_rocket"))
    if s3:
        return s3
    return _as_map(summary.get("stage4_rocket"))


def _get_n_universe_means(obj: Mapping[str, Any], key_suffix: str) -> float | None:
    for prefix in ("six_universe_", "five_universe_", ""):
        if obj.get(prefix + key_suffix) is not None:
            return _to_float(obj.get(prefix + key_suffix))
    return None


def _get_n_universe_means_map(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("six_universe_means", "five_universe_means"):
        m = _as_map(obj.get(key))
        if m:
            return m
    return {}


def _get_gate_maps(summary: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], str, Any, Any]:
    ge = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(ge.get("gates")) or _as_map(summary.get("gates"))
    details = (
        _as_map(ge.get("gate_details"))
        or _as_map(ge.get("details"))
        or _as_map(summary.get("gate_details"))
    )
    overall = str(
        ge.get("overall_status") or summary.get("overall_status") or "N/A"
    )
    n_passed = ge.get("n_passed")
    n_total = ge.get("n_total")
    if n_passed is None and gates:
        n_passed = sum(1 for v in gates.values() if _gate_status(v) == "PASS")
    if n_total is None and gates:
        n_total = len(gates)
    return gates, details, overall, n_passed, n_total


# ---------------------------------------------------------------------------
# Figure 1: 6W Primary Corpus, Interpolation & Raw LoRA L2 / Shape-Ratio
# ---------------------------------------------------------------------------


def plot_w6_corpus_and_interpolation(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 6W primary corpus Direct/Probe/Interp (A) and LoRA L2 + Effective Rank (B)."""
    out = _ensure_parent(out_path)
    s1 = _as_map(summary.get("stage1_primary"))
    corp_pu = _as_map(_as_map(s1.get("corpus_summary")).get("per_universe"))
    interp_pu = _as_map(_as_map(s1.get("interpolation")).get("per_universe"))
    shape_tbl = _as_map(summary.get("shape_ratio_scale_table"))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.2, 6.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25)
    head_mode = str(summary.get("primary_head_mode", "anchored_harmonic"))
    mode_tag = str(summary.get("mode", "N/A"))
    title = f"6-World LoRA-WD ({mode_tag}): Stage 1 Corpus ({head_mode}) & Scale Diagnostics"

    u_list = _ordered_universes(corp_pu, interp_pu, shape_tbl)
    if not u_list:
        _draw_placeholder(ax_l, "(A) Stage 1 6W Corpus: Direct vs Probe & Interp", "No stage1_primary.corpus_summary data")
        _draw_placeholder(ax_r, "(B) LoRA L2 Norm & Effective Rank by Universe", "No corpus L2 / effective rank data")
        fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    # ---- Left Panel: Direct vs Probe + Interp Direct ----
    x = np.arange(len(u_list), dtype=np.float64)
    bw = 0.34
    d_means: list[float] = []
    d_stds: list[float] = []
    p_means: list[float] = []
    p_stds: list[float] = []
    interp_xs: list[float] = []
    interp_ys: list[float] = []
    notes: list[tuple[int, str]] = []

    for idx, u in enumerate(u_list):
        ud = _as_map(corp_pu.get(u))
        dm, ds, pm, ps = _extract_corpus_direct_probe(ud)
        d_means.append(dm if dm is not None else 0.0)
        d_stds.append(ds if ds is not None else 0.0)
        p_means.append(pm if pm is not None else 0.0)
        p_stds.append(ps if ps is not None else 0.0)

        id_val = _to_float(_as_map(_as_map(interp_pu.get(u)).get("interp_direct_metric")).get("mean"))
        if id_val is not None:
            interp_xs.append(float(idx))
            interp_ys.append(id_val)

        f5 = _to_float(ud.get("mean_f_top5"))
        sa = _to_float(ud.get("mean_slot_acc"))
        ov_r = _to_float(ud.get("max_string_overlap_rate"))
        if f5 is not None:
            notes.append((idx, f"F5={_fmt_num(f5, 3)}"))
        elif sa is not None:
            notes.append((idx, f"slot={_fmt_num(sa, 3)}"))
        elif ov_r is not None:
            notes.append((idx, f"ov={_fmt_num(ov_r * 100.0, 1)}%"))

    b1 = ax_l.bar(
        x - bw / 2,
        d_means,
        width=bw,
        yerr=d_stds,
        capsize=3,
        color=_OI_BLUE,
        edgecolor="#0f172a",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        label="Direct Head",
        zorder=3,
    )
    b2 = ax_l.bar(
        x + bw / 2,
        p_means,
        width=bw,
        yerr=p_stds,
        capsize=3,
        color=_OI_SKY,
        edgecolor="#0f172a",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        label="Frozen Probe",
        zorder=3,
    )
    if interp_xs:
        ax_l.scatter(
            interp_xs,
            interp_ys,
            marker="D",
            s=60,
            color=_OI_VERMILION,
            edgecolor="#0f172a",
            linewidth=0.8,
            zorder=6,
            label="Interp Direct (50/50)",
        )
        for ix, iy in zip(interp_xs, interp_ys):
            idx_i = int(round(ix))
            bar_top = max(d_means[idx_i], p_means[idx_i], iy)
            if iy >= 0.72:
                anchor_y, y_off, va_al = iy, -22, "top"
            elif iy < 0.30:
                anchor_y, y_off, va_al = bar_top, 32, "bottom"
            else:
                anchor_y, y_off, va_al = bar_top, 16, "bottom"
            ax_l.annotate(
                f"Int {_fmt_num(iy, 2)}",
                (ix, iy),
                textcoords="offset points",
                xytext=(0, y_off + int(round((anchor_y - iy) * 140))),
                ha="center",
                va=va_al,
                fontsize=6.2,
                fontweight="bold",
                color=_OI_VERMILION,
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "#fff7ed",
                    "edgecolor": _OI_VERMILION,
                    "alpha": 0.92,
                    "linewidth": 0.6,
                },
                zorder=7,
            )

    for bar, mv, sv in zip(b1, d_means, d_stds):
        top = max(mv + sv, 0.0)
        ax_l.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.025,
            _fmt_num(mv, 3),
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=_OI_DARK,
        )
    for bar, mv, sv in zip(b2, p_means, p_stds):
        top = max(mv + sv, 0.0)
        ax_l.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.025,
            _fmt_num(mv, 3),
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#334155",
        )

    for idx, ntxt in notes:
        ax_l.text(
            float(idx),
            1.22,
            ntxt,
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color=_OI_GREEN,
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "#f0fdf4",
                "edgecolor": _OI_GREEN,
                "linewidth": 0.7,
            },
        )

    all_y_l = d_means + p_means + interp_ys
    ax_l.axhline(0.0, color="#0f172a", linewidth=0.8)
    ax_l.set_ylim(min(-0.12, min(all_y_l, default=0.0) - 0.14), max(1.38, max(all_y_l, default=1.0) + 0.24))
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([_disp_universe(u) for u in u_list], fontsize=8.6, fontweight="bold")
    ax_l.set_ylabel("Primary Corpus Metric (R² / Acc / EM)", fontsize=9.2, fontweight="bold")
    ax_l.set_title("(A) Stage 1 6W Corpus: Direct vs Probe & Weight Interpolation", fontsize=10.4, fontweight="bold", pad=10)
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white")

    # ---- Right Panel: Final LoRA L2 Norm + Effective Rank + Anchored Scale ----
    l2_vals = [_to_float(_as_map(corp_pu.get(u)).get("mean_final_lora_l2"), 0.0) or 0.0 for u in u_list]
    rk_vals = [_to_float(_as_map(corp_pu.get(u)).get("mean_effective_rank"), 0.0) or 0.0 for u in u_list]
    scales = [_to_float(_as_map(shape_tbl.get(u)).get("anchored_scale"), _to_float(_as_map(corp_pu.get(u)).get("anchored_scale"))) for u in u_list]

    b_l2 = ax_r.bar(
        x - 0.18,
        l2_vals,
        width=0.34,
        color=_OI_PURPLE,
        edgecolor="#0f172a",
        linewidth=0.6,
        label="Final LoRA L2 Norm",
        zorder=3,
    )
    ax_r2 = ax_r.twinx()
    b_rk = ax_r2.bar(
        x + 0.18,
        rk_vals,
        width=0.34,
        color=_OI_ORANGE,
        edgecolor="#0f172a",
        linewidth=0.6,
        alpha=0.88,
        label="Effective Rank",
        zorder=3,
    )

    for bar, v, sc in zip(b_l2, l2_vals, scales):
        sc_tag = f"\n(s={_fmt_num(sc, 0)})" if sc is not None else ""
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(max(l2_vals, default=1.0) * 0.02, 0.2),
            f"{_fmt_num(v, 2)}{sc_tag}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=_OI_DARK,
        )
    for bar, v in zip(b_rk, rk_vals):
        ax_r2.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(max(rk_vals, default=1.0) * 0.02, 0.2),
            _fmt_num(v, 1),
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#9a3412",
        )

    pos_l2 = [v for v in l2_vals if v > 1e-12]
    if len(pos_l2) >= 2:
        ratio = max(pos_l2) / min(pos_l2)
        ax_r.text(
            0.03,
            0.96,
            f"Raw L2 Spread: {_fmt_num(ratio, 2)}×",
            transform=ax_r.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=_OI_DARK,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#faf5ff", "edgecolor": _OI_PURPLE, "linewidth": 0.8},
        )

    ax_r.set_ylim(0.0, max(5.0, max(l2_vals, default=1.0) * 1.32))
    ax_r2.set_ylim(0.0, max(8.0, max(rk_vals, default=1.0) * 1.32))
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([_disp_universe(u) for u in u_list], fontsize=8.6, fontweight="bold")
    ax_r.set_ylabel("Mean Final LoRA L2 Norm", fontsize=9.2, fontweight="bold", color=_OI_PURPLE)
    ax_r2.set_ylabel("Mean Effective Rank", fontsize=9.2, fontweight="bold", color="#b45309")
    ax_r.set_title("(B) Cross-World LoRA L2 Scale Asymmetry & Effective Rank", fontsize=10.4, fontweight="bold", pad=10)
    ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax_r.spines["top"].set_visible(False)
    ax_r2.spines["top"].set_visible(False)
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Joint 6W SVD Retention & 24-Control Causal Evaluation
# ---------------------------------------------------------------------------


def plot_6w_svd_and_causal_controls(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Joint 6W norm_decoupled_group vs coord_zscore SVD (A) and 6-condition causal eval (B)."""
    out = _ensure_parent(out_path)
    s2 = _as_map(summary.get("stage2_wd_reflow"))
    svd = _as_map(s2.get("joint_6w_svd_comparison"))
    modes = _as_map(svd.get("modes"))
    ce = _as_map(s2.get("causal_evaluation"))
    ce_pu = _as_map(ce.get("per_universe"))

    fig, (ax_svd, ax_ce) = plt.subplots(1, 2, figsize=(16.4, 6.8), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.24)
    title = "6-World LoRA-WD: Joint SVD Balance (norm_decoupled_group) & 24-Control Causal Eval"

    # ---- Left Panel: Joint 6W SVD Retention ----
    nd_pu = _as_map(_as_map(modes.get("norm_decoupled_group")).get("per_universe"))
    cz_pu = _as_map(_as_map(modes.get("coord_zscore")).get("per_universe"))
    u_svd = _ordered_universes(nd_pu, cz_pu)
    if not u_svd:
        _draw_placeholder(ax_svd, "(A) Joint 6W SVD Energy Retention", "No joint_6w_svd_comparison data")
    else:
        xs = np.arange(len(u_svd), dtype=np.float64)
        bw = 0.34
        nd_ret = [_to_float(_as_map(nd_pu.get(u)).get("mean_energy_retention"), 0.0) or 0.0 for u in u_svd]
        cz_ret = [_to_float(_as_map(cz_pu.get(u)).get("mean_energy_retention"), 0.0) or 0.0 for u in u_svd]

        b_cz = ax_svd.bar(xs - bw / 2, cz_ret, width=bw, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.55, label="coord_zscore", zorder=3)
        b_nd = ax_svd.bar(xs + bw / 2, nd_ret, width=bw, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.55, label="norm_decoupled_group", zorder=3)

        for bar, v in zip(b_cz, cz_ret):
            ax_svd.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 3), ha="center", va="bottom", fontsize=6.3, color="#9a3412")
        for bar, v in zip(b_nd, nd_ret):
            ax_svd.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 3), ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=_OI_DARK)

        nd_min = _to_float(_as_map(modes.get("norm_decoupled_group")).get("min_domain_energy_retention"))
        cz_min = _to_float(_as_map(modes.get("coord_zscore")).get("min_domain_energy_retention"))
        raw_ratio = _to_float(svd.get("raw_l2_ratio"))
        dir_ratio = _to_float(svd.get("dir_l2_ratio"))
        badge_lines = []
        if nd_min is not None and cz_min is not None:
            badge_lines.append(f"Min Domain Ret: {_fmt_num(cz_min * 100.0, 1)}% -> {_fmt_num(nd_min * 100.0, 1)}%")
        if raw_ratio is not None and dir_ratio is not None:
            badge_lines.append(f"L2 Ratio: {_fmt_num(raw_ratio, 2)}× -> {_fmt_num(dir_ratio, 3)}×")
        if badge_lines:
            ax_svd.text(
                0.03,
                0.97,
                "\n".join(badge_lines),
                transform=ax_svd.transAxes,
                ha="left",
                va="top",
                fontsize=7.4,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.8},
                zorder=6,
            )

        ax_svd.set_ylim(0.0, 1.24)
        ax_svd.set_xticks(xs)
        ax_svd.set_xticklabels([_disp_universe(u) for u in u_svd], fontsize=8.6, fontweight="bold")
        ax_svd.set_ylabel("Mean SVD Energy Retention", fontsize=9.2, fontweight="bold")
        ax_svd.set_title("(A) Joint 6W SVD Retention: coord_zscore vs norm_decoupled_group", fontsize=10.3, fontweight="bold", pad=10)
        ax_svd.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_svd.spines["top"].set_visible(False)
        ax_svd.spines["right"].set_visible(False)
        ax_svd.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    # ---- Right Panel: 6-Condition Direct Plug-In Causal Eval ----
    u_ce = _ordered_universes(ce_pu)
    if not u_ce:
        _draw_placeholder(ax_ce, "(B) Stage 2: 6-Condition Direct Plug-In Causal Eval", "No causal_evaluation.per_universe data")
    else:
        xc = np.arange(len(u_ce), dtype=np.float64)
        n_c = len(_CONDITION_ORDER)
        bwc = 0.80 / n_c
        all_vals: list[float] = []
        all_tops: list[float] = []

        for ci, cond in enumerate(_CONDITION_ORDER):
            means: list[float] = []
            stds: list[float] = []
            for u in u_ce:
                cd = _as_map(_as_map(_as_map(ce_pu.get(u)).get("conditions")).get(cond))
                dm = _as_map(cd.get("direct_metric"))
                mv = _to_float(dm.get("mean"), 0.0) or 0.0
                sv = _to_float(dm.get("std"), 0.0) or 0.0
                means.append(mv)
                stds.append(sv)
                all_vals.extend([mv - sv, mv + sv])
                all_tops.append(mv + sv)

            off = (ci - (n_c - 1) / 2.0) * bwc
            bars = ax_ce.bar(
                xc + off,
                means,
                width=bwc,
                yerr=stds,
                capsize=2,
                color=_CONDITION_COLORS[cond],
                edgecolor="#0f172a",
                linewidth=0.45,
                error_kw={"elinewidth": 0.75, "ecolor": "#334155"},
                label=_CONDITION_LABELS[cond],
                zorder=3,
            )
            if cond == "matched":
                for bar, mv, sv in zip(bars, means, stds):
                    ax_ce.text(
                        bar.get_x() + bar.get_width() / 2,
                        max(mv + sv, mv, 0.0) + 0.04,
                        _fmt_num(mv, 2),
                        ha="center",
                        va="bottom",
                        fontsize=6.1,
                        fontweight="bold",
                        color=_OI_BLUE,
                    )

        for idx, u in enumerate(u_ce):
            dw = _as_map(_as_map(ce_pu.get(u)).get("direct_wins"))
            if dw:
                ok = sum(1 for v in dw.values() if bool(v))
                tot = len(dw)
                ax_ce.text(
                    float(idx),
                    max(1.20, max(all_tops, default=1.0) + 0.20),
                    f"{ok}/{tot}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=_OI_GREEN if ok == tot else _OI_VERMILION,
                    bbox={
                        "boxstyle": "round,pad=0.16",
                        "facecolor": "#f0fdf4" if ok == tot else "#fef2f2",
                        "edgecolor": _OI_GREEN if ok == tot else _OI_VERMILION,
                        "linewidth": 0.65,
                    },
                )

        dwc = _as_map(ce.get("direct_win_counts"))
        pwc = _as_map(ce.get("probe_win_counts"))
        d_tot, d_cmp = dwc.get("total_wins"), dwc.get("total_comparisons")
        p_tot, p_cmp = pwc.get("total_wins"), pwc.get("total_comparisons")
        if d_tot is not None and d_cmp is not None:
            btxt = f"Direct Wins: {int(d_tot)}/{int(d_cmp)}"
            if p_tot is not None and p_cmp is not None:
                btxt += f" | Probe Wins: {int(p_tot)}/{int(p_cmp)}"
            ax_ce.text(
                0.50,
                0.985,
                btxt,
                transform=ax_ce.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.8},
                zorder=7,
            )

        ax_ce.axhline(0.0, color="#0f172a", linewidth=0.9, zorder=2)
        y_lo = min([-0.35] + all_vals) - 0.22
        y_hi = max(1.85, max([1.1] + all_tops) + 0.72)
        ax_ce.set_ylim(y_lo, y_hi)
        ax_ce.set_xticks(xc)
        ax_ce.set_xticklabels([_disp_universe(u) for u in u_ce], fontsize=8.6, fontweight="bold")
        ax_ce.set_ylabel("0-Grad Direct Plug-In Metric", fontsize=9.2, fontweight="bold")
        ax_ce.set_title("(B) Stage 2: 6-Condition Direct Plug-In Causal Evaluation (24 Controls)", fontsize=10.3, fontweight="bold", pad=10)
        ax_ce.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_ce.spines["top"].set_visible(False)
        ax_ce.spines["right"].set_visible(False)
        ax_ce.legend(loc="lower right", ncol=3, fontsize=6.8, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Reflow Pareto Frontier & OOD Decay / Track 2A Anchor OFAT
# ---------------------------------------------------------------------------


def plot_reflow_pareto_and_ood_ofat(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Reflow 1/2/4-step Pareto (A) and OOD Rewired-Null Gate + Track 2A OFAT (B)."""
    out = _ensure_parent(out_path)
    s2 = _as_map(summary.get("stage2_wd_reflow"))
    rf = _as_map(s2.get("reflow"))
    ood = _as_map(s2.get("ofat_cond_ood_decay"))
    s3 = _get_stage3_rocket(summary)
    t2a_ofat = _as_map(_as_map(s3.get("track2a_labelless_sculpt")).get("anchor_weight_ofat"))

    fig, (ax_par, ax_ood) = plt.subplots(1, 2, figsize=(16.2, 6.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25)
    title = "6-World LoRA-WD: Reflow 1–4 Step Pareto & OOD Decay / Anchor OFAT"

    # ---- Left Panel: Reflow Pareto ----
    steps_eval = _as_map(rf.get("student_steps_eval"))
    t_lat = _as_map(rf.get("teacher_latency"))
    t_ode_ms = _to_float(t_lat.get("pure_ode_mean_ms"))
    t_direct = _get_n_universe_means(rf, "mean_direct_metric")
    if t_direct is None:
        t_direct = _to_float(rf.get("teacher_six_universe_mean_direct_metric"))
    t_probe = _get_n_universe_means(rf, "mean_probe_metric")
    if t_probe is None:
        t_probe = _to_float(rf.get("teacher_six_universe_mean_probe_metric"))
    t_steps = _to_float(rf.get("teacher_steps"), _to_float(t_lat.get("steps")))

    # Handle alternate keys cleanly
    if t_direct is None:
        for k in ("teacher_six_universe_mean_direct_metric", "teacher_five_universe_mean_direct_metric"):
            if rf.get(k) is not None:
                t_direct = _to_float(rf.get(k))
                break
    if t_probe is None:
        for k in ("teacher_six_universe_mean_probe_metric", "teacher_five_universe_mean_probe_metric"):
            if rf.get(k) is not None:
                t_probe = _to_float(rf.get(k))
                break

    s_entries: list[tuple[int, Mapping[str, Any]]] = []
    for sk, sv in steps_eval.items():
        sd = _as_map(sv)
        st_n = _to_float(sd.get("steps"))
        if st_n is None and str(sk).startswith("step_"):
            st_n = _to_float(str(sk)[5:])
        s_entries.append((int(st_n) if st_n is not None else 999, sd))
    s_entries.sort(key=lambda t: t[0])

    d_pts: list[tuple[float, float, str]] = []
    p_pts: list[tuple[float, float, str]] = []
    for st_n, sd in s_entries:
        lat = _as_map(sd.get("latency"))
        ode_ms = _to_float(lat.get("pure_ode_mean_ms"))
        if ode_ms is None or ode_ms <= 0.0:
            continue
        sp = _fmt_num(sd.get("pure_ode_speedup_ratio"), 1)
        dm = None
        pm = None
        for k in ("six_universe_mean_direct_metric", "five_universe_mean_direct_metric", "mean_direct_metric"):
            if sd.get(k) is not None:
                dm = _to_float(sd.get(k))
                break
        for k in ("six_universe_mean_probe_metric", "five_universe_mean_probe_metric", "mean_probe_metric"):
            if sd.get(k) is not None:
                pm = _to_float(sd.get(k))
                break
        rd = _to_float(sd.get("retention_vs_teacher_direct_mean"))
        rp = _to_float(sd.get("retention_vs_teacher_probe_mean"))
        if dm is not None:
            rd_s = f"{_fmt_num(rd * 100.0, 1)}%" if rd is not None else "N/A"
            d_pts.append((ode_ms, dm, f"{st_n}s D: {_fmt_num(dm, 3)} ({rd_s}, {sp}×)"))
        if pm is not None:
            rp_s = f"{_fmt_num(rp * 100.0, 1)}%" if rp is not None else "N/A"
            p_pts.append((ode_ms, pm, f"{st_n}s P: {_fmt_num(pm, 3)} ({rp_s}, {sp}×)"))

    has_teacher = t_ode_ms is not None and t_ode_ms > 0.0 and (t_direct is not None or t_probe is not None)
    if not d_pts and not p_pts and not has_teacher:
        _draw_placeholder(ax_par, "(A) Reflow 1/2/4-Step vs Teacher Pareto", "No stage2_wd_reflow.reflow data")
    else:
        all_x: list[float] = [x0 for x0, _, _ in d_pts] + [x0 for x0, _, _ in p_pts]
        all_y: list[float] = [y0 for _, y0, _ in d_pts] + [y0 for _, y0, _ in p_pts]
        if d_pts:
            ax_par.plot([x0 for x0, _, _ in d_pts], [y0 for _, y0, _ in d_pts], color=_OI_BLUE, linestyle="-", marker="o", markersize=7.2, linewidth=2.0, label="Reflow Direct", zorder=4)
        if p_pts:
            ax_par.plot([x0 for x0, _, _ in p_pts], [y0 for _, y0, _ in p_pts], color=_OI_GREEN, linestyle="--", marker="s", markersize=6.8, linewidth=2.0, label="Reflow Probe", zorder=4)

        if has_teacher and t_ode_ms is not None:
            all_x.append(t_ode_ms)
            t_st_s = _fmt_num(t_steps, 0) if t_steps is not None else "?"
            if t_direct is not None:
                all_y.append(t_direct)
                ax_par.scatter([t_ode_ms], [t_direct], marker="D", s=90, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.9, zorder=6, label=f"Teacher {t_st_s}s Direct")
                ax_par.axhline(t_direct, color=_OI_BLUE, linestyle=":", linewidth=1.0, alpha=0.55)
                ax_par.annotate(
                    f"Teacher {t_st_s}s D: {_fmt_num(t_direct, 3)}\n({_fmt_num(t_ode_ms, 2)} ms)",
                    (t_ode_ms, t_direct),
                    textcoords="offset points",
                    xytext=(18, -32),
                    ha="left",
                    va="top",
                    fontsize=6.4,
                    color=_OI_DARK,
                    arrowprops={"arrowstyle": "-", "color": _OI_VERMILION, "lw": 0.85},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff7ed", "edgecolor": _OI_VERMILION, "linewidth": 0.75},
                    zorder=8,
                )
            if t_probe is not None:
                all_y.append(t_probe)
                ax_par.scatter([t_ode_ms], [t_probe], marker="^", s=90, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.9, zorder=6, label=f"Teacher {t_st_s}s Probe")
                ax_par.axhline(t_probe, color=_OI_GREEN, linestyle=":", linewidth=1.0, alpha=0.55)
                ax_par.annotate(
                    f"Teacher {t_st_s}s P: {_fmt_num(t_probe, 3)}",
                    (t_ode_ms, t_probe),
                    textcoords="offset points",
                    xytext=(18, 28),
                    ha="left",
                    va="bottom",
                    fontsize=6.4,
                    color=_OI_DARK,
                    arrowprops={"arrowstyle": "-", "color": _OI_ORANGE, "lw": 0.85},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fefce8", "edgecolor": _OI_ORANGE, "linewidth": 0.75},
                    zorder=8,
                )

        p_offsets = [(-10, 22, "right"), (-2, 52, "center"), (8, 14, "left")]
        for idx, (xv, yv, lbl) in enumerate(p_pts):
            x_off, y_off, ha_al = p_offsets[idx] if idx < len(p_offsets) else (0, 22 + idx * 18, "center")
            ax_par.annotate(
                lbl,
                (xv, yv),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha_al,
                va="bottom",
                fontsize=5.9,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "-", "color": _OI_GREEN, "lw": 0.8, "alpha": 0.75},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.7},
                zorder=7,
            )
        d_offsets = [(-10, -22, "right"), (-2, -52, "center"), (8, -14, "left")]
        for idx, (xv, yv, lbl) in enumerate(d_pts):
            x_off, y_off, ha_al = d_offsets[idx] if idx < len(d_offsets) else (0, -22 - idx * 18, "center")
            ax_par.annotate(
                lbl,
                (xv, yv),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha_al,
                va="top",
                fontsize=5.9,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "-", "color": _OI_BLUE, "lw": 0.8, "alpha": 0.75},
                bbox={"boxstyle": "round,pad=0.20", "facecolor": "#eff6ff", "edgecolor": _OI_BLUE, "linewidth": 0.7},
                zorder=7,
            )

        y_lo, y_hi = min(all_y), max(all_y)
        y_span = max(y_hi - y_lo, 0.05)
        ax_par.set_ylim(y_lo - y_span * 0.92, y_hi + y_span * 0.98)
        ax_par.set_xscale("log")
        ax_par.set_xlim(min(all_x) * 0.08, max(all_x) * 4.2)
        ax_par.set_xlabel("Pure ODE Mean Latency (ms, log scale)", fontsize=9.2, fontweight="bold")
        ax_par.set_ylabel("6-Universe Mean Metric (Direct & Probe)", fontsize=9.2, fontweight="bold")
        ax_par.set_title("(A) Reflow 1/2/4-Step vs Teacher Pareto Frontier", fontsize=10.3, fontweight="bold", pad=10)
        ax_par.grid(True, which="both", linestyle="--", alpha=0.30)
        ax_par.spines["top"].set_visible(False)
        ax_par.spines["right"].set_visible(False)
        ax_par.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", ncol=2)

    # ---- Right Panel: OOD Decay OFAT (Rewired-Null Gate) & Track 2A Drift OFAT ----
    rew_cmp = _as_map(ood.get("rewired_comparison"))
    u_ood = _ordered_universes(rew_cmp)
    if not u_ood:
        _draw_placeholder(ax_ood, "(B) OOD Decay OFAT & Track 2A Anchor Diagnostics", "No ofat_cond_ood_decay data")
    else:
        xo = np.arange(len(u_ood), dtype=np.float64)
        bw = 0.25
        deg_on = [_to_float(_as_map(_as_map(rew_cmp.get(u)).get("rewired_deg")).get("ood_gate_on_mean"), 0.0) or 0.0 for u in u_ood]
        er_on = [_to_float(_as_map(_as_map(rew_cmp.get(u)).get("rewired_er")).get("ood_gate_on_mean"), 0.0) or 0.0 for u in u_ood]
        deg_off = [_to_float(_as_map(_as_map(rew_cmp.get(u)).get("rewired_deg")).get("ood_gate_off_mean"), 1.0) or 1.0 for u in u_ood]

        b_off = ax_ood.bar(xo - bw, deg_off, width=bw, color=_OI_SLATE, edgecolor="#0f172a", linewidth=0.55, label="OOD OFF (gate=1.0)", zorder=3)
        b_d_on = ax_ood.bar(xo, deg_on, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.55, label="RwDeg (OOD ON)", zorder=3)
        b_e_on = ax_ood.bar(xo + bw, er_on, width=bw, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.55, label="RwER (OOD ON)", zorder=3)

        for bar, v in zip(b_d_on, deg_on):
            ax_ood.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=_OI_DARK)
        for bar, v in zip(b_e_on, er_on):
            ax_ood.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=_OI_DARK)
        for bar, v in zip(b_off, deg_off):
            ax_ood.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 1), ha="center", va="bottom", fontsize=6.0, color="#334155")

        in_dom_diff = _to_float(ood.get("in_domain_max_abs_diff"))
        n_checked = ood.get("n_in_domain_worlds_checked")
        mean_rew = _to_float(ood.get("mean_rewired_ood_gate"))
        lines = [
            f"In-Domain Δ (ON vs OFF): {_fmt_num(in_dom_diff, 4)} ({_fmt(n_checked, 0)}W checked)",
            f"Mean Rewired OOD Gate: {_fmt_num(mean_rew, 4)}",
        ]
        drop0 = _to_float(t2a_ofat.get("regression_drop_w0"))
        drop2 = _to_float(t2a_ofat.get("regression_drop_w2"))
        red_r = _to_float(t2a_ofat.get("regression_drop_reduction_ratio"))
        if drop0 is not None and drop2 is not None:
            pct = (red_r or 0.0) * 100.0
            pct_str = f"-{_fmt_num(pct, 1)}%" if pct > 0.05 else f"{_fmt_num(pct, 1)}%"
            lines.append(
                f"T2A Anchor OFAT Drop: {_fmt_num(drop0, 3)} -> {_fmt_num(drop2, 3)} ({pct_str})"
            )

        ax_ood.text(
            0.03,
            0.97,
            "\n".join(lines),
            transform=ax_ood.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=_OI_DARK,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.8},
            zorder=6,
        )

        ax_ood.set_ylim(0.0, 1.38)
        ax_ood.set_xticks(xo)
        ax_ood.set_xticklabels([_disp_universe(u) for u in u_ood], fontsize=8.6, fontweight="bold")
        ax_ood.set_ylabel("OOD Gate Value (1.0 = Unattenuated)", fontsize=9.2, fontweight="bold")
        ax_ood.set_title("(B) cond_ood_decay_scale OFAT: Bit-Exact In-Domain & Null Gate", fontsize=10.3, fontweight="bold", pad=10)
        ax_ood.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_ood.spines["top"].set_visible(False)
        ax_ood.spines["right"].set_visible(False)
        ax_ood.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: 6W 2-Stage Rocket Curves (2x4 GridSpec: 6 universes + Summary + Track 2A)
# ---------------------------------------------------------------------------


def plot_6w_two_stage_rocket_curves(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 2x4 GridSpec of 6-universe Track 2B curves (A..F), Final Summary (G) & Track 2A (H)."""
    out = _ensure_parent(out_path)
    s3 = _get_stage3_rocket(summary)
    t2b = _as_map(s3.get("track2b_supervised_ttt"))
    t2a = _as_map(s3.get("track2a_labelless_sculpt"))
    t2a_pu = _as_map(t2a.get("per_universe"))
    pu = _as_map(t2b.get("per_universe"))
    u_list = _ordered_universes(pu)
    final_step = _to_float(t2b.get("final_step"), _to_float(t2b.get("ttt_steps"), 100.0))
    final_step_int = int(final_step) if final_step is not None else 100

    fig = plt.figure(figsize=(18.4, 9.6), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 4, figure=fig, wspace=0.28, hspace=0.36)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]
    title = f"6-World 2-Stage Rocket: Track 2B Supervised TTT (Steps 0 -> {final_step_int}) & Track 2A"

    if not u_list:
        for i, ax in enumerate(axes):
            _draw_placeholder(ax, f"Panel {i + 1}", "No stage3_rocket.track2b_supervised_ttt data")
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    legend_handles: dict[str, Any] = {}
    for idx in range(6):
        ax = axes[idx]
        if idx >= len(u_list):
            ax.set_axis_off()
            continue
        u = u_list[idx]
        ud = _as_map(pu.get(u))
        inits = _as_map(ud.get("inits"))
        sd = _as_map(ud.get("summary_deltas"))

        init_keys = [k for k in _INIT_ORDER if k in inits] + sorted(
            k for k in inits.keys() if k not in _INIT_ORDER
        )
        all_y: list[float] = []
        all_x: list[float] = []
        for ik in init_keys:
            traj = _as_list(_as_map(inits.get(ik)).get("trajectory_mean"))
            pts: list[tuple[float, float]] = []
            for pt in traj:
                pm = _as_map(pt)
                st = _to_float(pm.get("step"))
                dm = _to_float(pm.get("direct_metric"))
                if st is not None and dm is not None:
                    pts.append((st, dm))
            pts.sort(key=lambda t: t[0])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_x.extend(xs)
            all_y.extend(ys)
            st_cfg = _INIT_STYLES.get(
                ik,
                {
                    "label": ik,
                    "color": _OI_PURPLE,
                    "linestyle": "-",
                    "marker": "o",
                    "linewidth": 1.5,
                    "zorder": 3,
                },
            )
            (line,) = ax.plot(
                xs,
                ys,
                color=st_cfg["color"],
                linestyle=st_cfg["linestyle"],
                marker=st_cfg["marker"],
                markersize=4.8,
                linewidth=st_cfg["linewidth"],
                label=st_cfg["label"],
                zorder=st_cfg["zorder"],
            )
            if ik not in legend_handles:
                legend_handles[ik] = line

        r4_s0 = _to_float(sd.get("reflow4_step0_direct"))
        r4_fin = _to_float(sd.get("reflow4_final_direct"))
        if r4_s0 is not None and r4_fin is not None:
            ax.text(
                0.97,
                0.06,
                f"R4: {_fmt_num(r4_s0, 3)} -> {_fmt_num(r4_fin, 3)}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=_OI_BLUE,
                bbox={
                    "boxstyle": "round,pad=0.20",
                    "facecolor": "#eff6ff",
                    "edgecolor": _OI_BLUE,
                    "linewidth": 0.7,
                },
            )

        ax.axhline(0.0, color="#0f172a", linewidth=0.75, alpha=0.55)
        y_lo = min(-0.08, min(all_y, default=0.0) - 0.14)
        y_hi = max(1.08, max(all_y, default=1.0) + 0.12)
        ax.set_ylim(y_lo, y_hi)
        if all_x:
            ax.set_xticks(sorted(set(all_x)))
        ax.set_xlabel("TTT Step", fontsize=8.4, fontweight="bold")
        ax.set_ylabel("Direct Metric", fontsize=8.4, fontweight="bold")
        ax.set_title(f"({chr(65 + idx)}) {_disp_universe(u)}", fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- Panel 7 (G): Final Step Track 2B Comparison ----
    ax7 = axes[6]
    xf = np.arange(len(u_list), dtype=np.float64)
    bwf = 0.19
    comp_specs = [
        ("reflow4_final_direct", "R4", _OI_BLUE),
        ("reflow1_final_direct", "R1", _OI_GREEN),
        ("matched_l2_random_final_direct", "Rand", _OI_ORANGE),
        ("rewired_deg_final_direct", "RwDeg", _OI_VERMILION),
    ]
    all_fin: list[float] = []
    r1_vals = [
        _to_float(_as_map(_as_map(pu.get(u)).get("summary_deltas")).get("reflow1_final_direct"), 0.0) or 0.0
        for u in u_list
    ]
    for i, (key, lbl, col) in enumerate(comp_specs):
        vals = [
            _to_float(_as_map(_as_map(pu.get(u)).get("summary_deltas")).get(key), 0.0) or 0.0
            for u in u_list
        ]
        all_fin.extend(vals)
        off = (i - 1.5) * bwf
        bars = ax7.bar(xf + off, vals, width=bwf, color=col, edgecolor="#0f172a", linewidth=0.45, label=lbl, zorder=3)
        if i == 0:
            for bar, v, v_r1 in zip(bars, vals, r1_vals):
                if v_r1 > v + 0.02:
                    ax7.text(
                        bar.get_x() + bar.get_width() * 0.90,
                        max(v, 0.0) + 0.02,
                        _fmt_num(v, 2),
                        ha="right",
                        va="bottom",
                        fontsize=5.2,
                        fontweight="bold",
                        color=_OI_BLUE,
                    )
                else:
                    ax7.text(
                        bar.get_x() + bar.get_width() / 2,
                        max(v, 0.0) + 0.02,
                        _fmt_num(v, 2),
                        ha="center",
                        va="bottom",
                        fontsize=5.2,
                        fontweight="bold",
                        color=_OI_DARK,
                    )

    ax7.axhline(0.0, color="#0f172a", linewidth=0.8)
    ax7.set_ylim(min(-0.08, min(all_fin, default=0.0) - 0.10), max(1.22, max(all_fin, default=1.0) + 0.24))
    ax7.set_xticks(xf)
    ax7.set_xticklabels([_disp_universe(u)[:4] for u in u_list], fontsize=7.8, fontweight="bold")
    ax7.set_ylabel(f"Step-{final_step_int} Direct", fontsize=8.4, fontweight="bold")
    ax7.set_title(f"(G) Track 2B Final Step-{final_step_int} Direct", fontsize=10.2, fontweight="bold", pad=8)
    ax7.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax7.spines["top"].set_visible(False)
    ax7.spines["right"].set_visible(False)
    ax7.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", ncol=2)

    # ---- Panel 8 (H): Track 2A Labelless Sculpting Direct (Step 0 vs Final) ----
    ax8 = axes[7]
    u_2a = _ordered_universes(t2a_pu)
    if not u_2a:
        _draw_placeholder(ax8, "(H) Track 2A Labelless Sculpting", "No track2a_labelless_sculpt data")
    else:
        x2a = np.arange(len(u_2a), dtype=np.float64)
        bw2 = 0.25
        s0 = [_to_float(_as_map(t2a_pu.get(u)).get("reflow_4step_step0_direct"), 0.0) or 0.0 for u in u_2a]
        sf = [_to_float(_as_map(t2a_pu.get(u)).get("reflow_4step_final_direct"), 0.0) or 0.0 for u in u_2a]
        srw = [_to_float(_as_map(t2a_pu.get(u)).get("rewired_deg_final_direct"), 0.0) or 0.0 for u in u_2a]

        ax8.bar(x2a - bw2, s0, width=bw2, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.45, label="R4 Step 0", zorder=3)
        b_sf = ax8.bar(x2a, sf, width=bw2, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.45, label="R4 Final", zorder=3)
        ax8.bar(x2a + bw2, srw, width=bw2, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.45, label="RwDeg Final", zorder=3)
        for bar, v in zip(b_sf, sf):
            ax8.text(bar.get_x() + bar.get_width() / 2, max(v, 0.0) + 0.02, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=_OI_DARK)

        all_2a = s0 + sf + srw
        ax8.axhline(0.0, color="#0f172a", linewidth=0.8)
        ax8.set_ylim(min(-0.12, min(all_2a, default=0.0) - 0.14), max(1.22, max(all_2a, default=1.0) + 0.24))
        ax8.set_xticks(x2a)
        ax8.set_xticklabels([_disp_universe(u)[:4] for u in u_2a], fontsize=7.8, fontweight="bold")
        ax8.set_ylabel("Direct Metric", fontsize=8.4, fontweight="bold")
        ax8.set_title("(H) Track 2A Labelless Sculpting", fontsize=10.2, fontweight="bold", pad=8)
        ax8.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax8.spines["top"].set_visible(False)
        ax8.spines["right"].set_visible(False)
        ax8.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white")

    if legend_handles:
        ordered_h = [legend_handles[k] for k in _INIT_ORDER if k in legend_handles] + [
            v for k, v in legend_handles.items() if k not in _INIT_ORDER
        ]
        ordered_l = [h.get_label() for h in ordered_h]
        fig.legend(
            ordered_h,
            ordered_l,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=min(5, len(ordered_h)),
            fontsize=8.6,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
        )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Dynamic Findings & Standalone HTML Report
# ---------------------------------------------------------------------------


def _build_dynamic_findings(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    gates, details, overall, n_passed, n_total = _get_gate_maps(summary)
    if gates:
        failed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "FAIL"]
        passed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "PASS"]
        if failed_gates:
            reasons: list[str] = []
            for gk in failed_gates:
                d = _as_map(details.get(gk))
                false_keys = [str(k) for k, v in sorted(d.items()) if v is False]
                reasons.append(f"{gk}: {', '.join(false_keys)}" if false_keys else gk)
            items.append(
                (
                    f"Gate Verdict: {len(passed_gates)}/{len(gates)} PASS ({html.escape(overall)})",
                    "Failed check(s): " + html.escape("; ".join(reasons)) + ".",
                )
            )
        else:
            items.append(
                (
                    f"Gate Verdict: {len(passed_gates)}/{len(gates)} PASS ({html.escape(overall)})",
                    "All recorded pre-registered S3B gates passed.",
                )
            )

    s1 = _as_map(summary.get("stage1_primary"))
    ov = _as_map(s1.get("test_vs_corpus_anchor_overlap"))
    ov_mean = _to_float(ov.get("overall_mean_overlap_ratio"))
    ov_max = _to_float(ov.get("overall_max_overlap_ratio"))
    if ov_mean is not None or ov_max is not None:
        items.append(
            (
                "Test vs Corpus Ghost Anchor Overlap",
                f"Mean anchor overlap is {_fmt_num((ov_mean or 0.0) * 100.0, 2)}% "
                f"(max {_fmt_num((ov_max or 0.0) * 100.0, 2)}%) while train/probe/eval splits remain strictly disjoint.",
            )
        )

    s2 = _as_map(summary.get("stage2_wd_reflow"))
    svd = _as_map(s2.get("joint_6w_svd_comparison"))
    modes = _as_map(svd.get("modes"))
    if modes:
        nd_min = _to_float(_as_map(modes.get("norm_decoupled_group")).get("min_domain_energy_retention"))
        cz_min = _to_float(_as_map(modes.get("coord_zscore")).get("min_domain_energy_retention"))
        raw_r = _to_float(svd.get("raw_l2_ratio"))
        dir_r = _to_float(svd.get("dir_l2_ratio"))
        items.append(
            (
                "6W Weight Scale Asymmetry & norm_decoupled_group",
                f"Raw LoRA L2 spread {_fmt_num(raw_r, 2)}× normalized to direction L2 ratio {_fmt_num(dir_r, 4)}×; "
                f"minimum per-domain SVD retention improved from {_fmt_num((cz_min or 0.0) * 100.0, 2)}% (coord_zscore) "
                f"to {_fmt_num((nd_min or 0.0) * 100.0, 2)}% (norm_decoupled_group).",
            )
        )

    ood = _as_map(s2.get("ofat_cond_ood_decay"))
    if ood:
        items.append(
            (
                "OOD Decay OFAT & Serialization",
                f"In-domain max |Δ|={_fmt_num(ood.get('in_domain_max_abs_diff'), 6)} across "
                f"{_fmt(ood.get('n_in_domain_worlds_checked'), 0)} worlds; mean Rewired-Null OOD gate="
                f"{_fmt_num(ood.get('mean_rewired_ood_gate'), 4)}.",
            )
        )

    s3 = _get_stage3_rocket(summary)
    t2a_ofat = _as_map(_as_map(s3.get("track2a_labelless_sculpt")).get("anchor_weight_ofat"))
    if t2a_ofat:
        pct_val = (_to_float(t2a_ofat.get("regression_drop_reduction_ratio")) or 0.0) * 100.0
        pct_str = f"-{_fmt_num(pct_val, 1)}%" if pct_val > 0.05 else f"{_fmt_num(pct_val, 1)}%"
        items.append(
            (
                "Track 2A Latent Anchor Trade-off",
                f"Regression direct drop reduced from {_fmt_num(t2a_ofat.get('regression_drop_w0'), 4)} (w=0) "
                f"to {_fmt_num(t2a_ofat.get('regression_drop_w2'), 4)} (w=2, {pct_str}).",
            )
        )

    return items


def render_w6_lora_wd_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    output_html: str | Path,
) -> Path:
    """Render a standalone single-file HTML report embedding all 4 PNGs as base64."""
    out = _ensure_parent(output_html)

    gates, details, overall_status, n_passed, n_total = _get_gate_maps(summary)
    runtime = _as_map(summary.get("runtime"))
    resume = _as_map(summary.get("resume_telemetry"))
    ast_chk = _as_map(summary.get("ast_self_check"))
    s1 = _as_map(summary.get("stage1_primary"))
    corp_sum = _as_map(s1.get("corpus_summary"))
    corp_pu = _as_map(corp_sum.get("per_universe"))
    test_pu = _as_map(_as_map(s1.get("test_targets_summary")).get("per_universe"))
    interp_pu = _as_map(_as_map(s1.get("interpolation")).get("per_universe"))
    ov = _as_map(s1.get("test_vs_corpus_anchor_overlap"))
    s2 = _as_map(summary.get("stage2_wd_reflow"))
    svd = _as_map(s2.get("joint_6w_svd_comparison"))
    svd_modes = _as_map(svd.get("modes"))
    ce = _as_map(s2.get("causal_evaluation"))
    ce_pu = _as_map(ce.get("per_universe"))
    rf = _as_map(s2.get("reflow"))
    t_rt = _as_map(s2.get("teacher_checkpoint_roundtrip"))
    s_rt = _as_map(rf.get("student_checkpoint_roundtrip"))
    s3 = _get_stage3_rocket(summary)
    t2a = _as_map(s3.get("track2a_labelless_sculpt"))
    t2a_ofat = _as_map(t2a.get("anchor_weight_ofat"))
    t2a_pu = _as_map(t2a.get("per_universe"))
    t2b = _as_map(s3.get("track2b_supervised_ttt"))
    t2b_pu = _as_map(t2b.get("per_universe"))

    nmeans = _get_n_universe_means_map(ce)
    dwc = _as_map(ce.get("direct_win_counts"))
    pwc = _as_map(ce.get("probe_win_counts"))
    s1_step1 = _as_map(_as_map(rf.get("student_steps_eval")).get("step_1"))
    s1_ret = _to_float(s1_step1.get("retention_vs_teacher_direct_mean"))
    s1_sp = _to_float(s1_step1.get("pure_ode_speedup_ratio"))
    nd_min = _to_float(_as_map(svd_modes.get("norm_decoupled_group")).get("min_domain_energy_retention"))
    cz_min = _to_float(_as_map(svd_modes.get("coord_zscore")).get("min_domain_energy_retention"))
    grp_sd = _as_map(_as_map(t2b_pu.get("group")).get("summary_deltas"))

    kpi_cards = [
        (
            "Overall Gate",
            f"{_status_badge(overall_status)}",
            f"{_fmt(n_passed, 0)}/{_fmt(n_total, 0)} gates passed",
        ),
        (
            "6W Causal Direct / Probe",
            f"{_fmt_num(nmeans.get('matched_direct'), 4)} / {_fmt_num(nmeans.get('matched_probe'), 4)}",
            f"Wins: D {_fmt(dwc.get('total_wins'), 0)}/{_fmt(dwc.get('total_comparisons'), 0)} | P {_fmt(pwc.get('total_wins'), 0)}/{_fmt(pwc.get('total_comparisons'), 0)}",
        ),
        (
            "6W SVD Retention (ND vs CZ)",
            f"{_fmt_num(nd_min * 100.0 if nd_min is not None else None, 1)}% vs {_fmt_num(cz_min * 100.0 if cz_min is not None else None, 1)}%",
            f"L2 Ratio: {_fmt_num(svd.get('raw_l2_ratio'), 2)}× -> {_fmt_num(svd.get('dir_l2_ratio'), 3)}×",
        ),
        (
            "1-Step Reflow",
            f"{_fmt_num(s1_sp, 2)}× ODE",
            f"Direct ret: {_fmt_num(s1_ret * 100.0 if s1_ret is not None else None, 1)}%",
        ),
        (
            "World #6 (Group) T2B",
            f"{_fmt_num(grp_sd.get('reflow4_step0_direct'), 3)} -> {_fmt_num(grp_sd.get('reflow4_final_direct'), 3)}",
            (
                f"Track 2A Drop Cut: "
                f"{('-' + _fmt_num((_to_float(t2a_ofat.get('regression_drop_reduction_ratio')) or 0.0) * 100.0, 1) + '%') if ((_to_float(t2a_ofat.get('regression_drop_reduction_ratio')) or 0.0) * 100.0) > 0.05 else (_fmt_num((_to_float(t2a_ofat.get('regression_drop_reduction_ratio')) or 0.0) * 100.0, 1) + '%')}"
            ),
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    gate_cards: list[str] = []
    for gk in sorted(gates.keys()):
        st = _gate_status(gates.get(gk))
        det = _as_map(details.get(gk))
        det_pairs = [f"{html.escape(str(k))}={_fmt(v, 4)}" for k, v in sorted(det.items())]
        gate_cards.append(
            f'<div class="gate-card">'
            f'<div class="gate-head"><strong>{html.escape(str(gk))}</strong> {_status_badge(st)}</div>'
            f'<div class="gate-det">{"; ".join(det_pairs) or "—"}</div>'
            f"</div>"
        )
    if not gate_cards:
        gate_cards.append(
            '<div class="gate-card"><div class="gate-head"><strong>Gates</strong> '
            '<span class="badge info">N/A</span></div>'
            '<div class="gate-det">No gate_evaluation data present.</div></div>'
        )

    findings = _build_dynamic_findings(summary)
    findings_html = ""
    if findings:
        lis = "".join(f"<li><strong>{html.escape(h)}:</strong> {b}</li>" for h, b in findings)
        findings_html = (
            '<section class="card warn-card">'
            "<h2>Honest Scientific Caveats, Gate Audit &amp; Boundary Notes</h2>"
            f'<ul class="findings">{lis}</ul></section>'
        )

    meta_rows = [
        ("Experiment / Schema", f"{html.escape(str(summary.get('experiment', 'N/A')))} / {html.escape(str(summary.get('schema_version', 'legacy/minimal')))}"),
        ("Primary Head Mode / Scale Rule", f"<code>{html.escape(str(summary.get('primary_head_mode', 'N/A')))}</code> | <code>{html.escape(str(summary.get('shape_ratio_scale_rule', 'N/A')))}</code>"),
        ("Device / AMP / Mode", f"{html.escape(str(runtime.get('device', 'N/A')))} | amp={html.escape(str(runtime.get('amp_dtype', 'N/A')))} | mode={html.escape(str(summary.get('mode', 'N/A')))}"),
        ("Elapsed Time / Sampling", f"{_fmt_num(summary.get('elapsed_seconds'), 2)} s | sampling={html.escape(str(summary.get('ghost_state_sampling_version', 'N/A')))}"),
        ("Backbone Fingerprint (SHA-256)", f"<code>{html.escape(str(summary.get('canonical_backbone_fingerprint_sha256', 'N/A'))[:24])}...</code>"),
        ("Trainable Params / Layer Groups", f"{_fmt(summary.get('trainable_param_count'), 0)} | groups={_fmt(summary.get('n_layer_groups'), 0)}"),
        ("Resume Telemetry", f"enabled={_fmt(resume.get('resume_enabled'))} | corpus={_fmt(resume.get('trained_primary_corpus_count'), 0)}/{_fmt(resume.get('resumed_primary_corpus_count'), 0)} | test={_fmt(resume.get('trained_primary_test_count'), 0)}/{_fmt(resume.get('resumed_primary_test_count'), 0)}"),
        ("Anchor Overlap (test vs corpus)", f"mean={_fmt_num(ov.get('overall_mean_overlap_ratio'), 4)} | max={_fmt_num(ov.get('overall_max_overlap_ratio'), 4)}"),
        ("AST Self-Check", f"pass={_fmt(ast_chk.get('pass'))} | inv1_pass={_fmt(ast_chk.get('inv1_pass'))} | bare_assert={_fmt(ast_chk.get('bare_assert_count'), 0)}"),
        ("Teacher / Student v3 Roundtrip", f"teacher={_fmt(t_rt.get('exact_roundtrip'))} (diff={_fmt_num(t_rt.get('max_abs_diff'), 6)}) | student={_fmt(s_rt.get('exact_roundtrip'))} (diff={_fmt_num(s_rt.get('max_abs_diff'), 6)})"),
    ]
    meta_rows_html = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in meta_rows)

    u_all = _ordered_universes(corp_pu, test_pu, ce_pu, t2a_pu, t2b_pu)
    s1_rows: list[str] = []
    for u in u_all:
        cd = _as_map(corp_pu.get(u))
        td = _as_map(test_pu.get(u))
        id_m = _to_float(_as_map(_as_map(interp_pu.get(u)).get("interp_direct_metric")).get("mean"))
        ip_m = _to_float(_as_map(_as_map(interp_pu.get(u)).get("interp_probe_metric")).get("mean"))
        cdm, cds, cpm, cps = _extract_corpus_direct_probe(cd)
        tdm, tds, tpm, tps = _extract_corpus_direct_probe(td)
        s1_rows.append(
            "<tr>"
            f"<td><code>{html.escape(u)}</code></td>"
            f"<td>{_fmt_pm(cdm, cds, 4)}</td>"
            f"<td>{_fmt_pm(cpm, cps, 4)}</td>"
            f"<td>{_fmt_num(cd.get('mean_final_lora_l2'), 2)}</td>"
            f"<td>{_fmt_num(cd.get('mean_effective_rank'), 2)}</td>"
            f"<td>{_fmt_pm(tdm, tds, 4)}</td>"
            f"<td>{_fmt_pm(tpm, tps, 4)}</td>"
            f"<td>{_fmt_num(id_m, 4)} / {_fmt_num(ip_m, 4)}</td>"
            "</tr>"
        )

    s2_rows: list[str] = []
    for u in _ordered_universes(ce_pu):
        conds = _as_map(_as_map(ce_pu.get(u)).get("conditions"))
        dw = _as_map(_as_map(ce_pu.get(u)).get("direct_wins"))
        pw = _as_map(_as_map(ce_pu.get(u)).get("probe_wins"))
        m = _as_map(conds.get("matched"))
        r_i = _as_map(conds.get("random_init"))
        sw = _as_map(conds.get("swapped"))
        rwd = _as_map(conds.get("rewired_deg"))
        rwe = _as_map(conds.get("rewired_er"))
        orc = _as_map(conds.get("supervised_oracle"))
        dw_ok = sum(1 for v in dw.values() if bool(v))
        pw_ok = sum(1 for v in pw.values() if bool(v))
        s2_rows.append(
            "<tr>"
            f"<td><code>{html.escape(u)}</code></td>"
            f"<td>{_fmt_pm(_as_map(m.get('direct_metric')).get('mean'), _as_map(m.get('direct_metric')).get('std'), 4)}</td>"
            f"<td>{_fmt_pm(_as_map(m.get('probe_metric')).get('mean'), _as_map(m.get('probe_metric')).get('std'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(r_i.get('direct_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(sw.get('direct_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(rwd.get('direct_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(rwe.get('direct_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(orc.get('direct_metric')).get('mean'), 4)}</td>"
            f"<td>D {dw_ok}/{len(dw) if dw else 0} | P {pw_ok}/{len(pw) if pw else 0}</td>"
            "</tr>"
        )

    fig_specs = [
        ("01_w6_corpus_and_interpolation", "Figure 1 — Stage 1 6W Corpus, Interpolation & LoRA Scale Diagnostics"),
        ("02_6w_svd_and_causal_controls", "Figure 2 — Stage 2 Joint 6W SVD Retention & 24-Control Causal Evaluation"),
        ("03_reflow_pareto_and_ood_ofat", "Figure 3 — Stage 2 Reflow 1–4 Step Pareto & OOD Decay / Anchor OFAT"),
        ("04_6w_two_stage_rocket_curves", "Figure 4 — Stage 3 6-Universe 2-Stage Rocket (Track 2A & Track 2B)"),
    ]
    fig_blocks: list[str] = []
    for key, cap in fig_specs:
        raw_p = image_paths.get(key)
        if raw_p is None:
            continue
        p = Path(raw_p)
        if not p.is_file():
            continue
        b64 = _encode_png_base64(p)
        fig_blocks.append(
            f'<section class="card"><h2>{html.escape(cap)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}" /></section>'
        )

    schema_ver = html.escape(str(summary.get("schema_version", "legacy/minimal")))
    created_at = html.escape(str(summary.get("created_at", "N/A")))
    elapsed = _fmt_num(summary.get("elapsed_seconds"), 1)
    device_s = html.escape(str(runtime.get("device", "N/A")))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — 6-World LoRA-WD &amp; 2-Stage Rocket Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; line-height: 1.48; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 24px; }}
  header {{ background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; color: #f8fafc; padding: 22px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #94a3b8; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #f8fafc; margin-bottom: 4px; }}
  .kpi-sub {{ font-size: 11.5px; color: #cbd5e1; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .warn-card {{ background: #2d1f14; border-color: #d97706; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #f8fafc; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
  .gate-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }}
  .gate-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }}
  .gate-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; color: #f8fafc; }}
  .gate-det {{ font-size: 11px; color: #94a3b8; font-family: ui-monospace, SFMono-Regular, monospace; word-break: break-word; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #e2e8f0; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #172033; }}
  code {{ color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #14532d; color: #86efac; border: 1px solid #22c55e; }}
  .badge.fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
  .badge.partial {{ background: #78350f; color: #fde68a; border: 1px solid #f59e0b; }}
  .badge.info {{ background: #1e3a8a; color: #93c5fd; border: 1px solid #3b82f6; }}
  .table-wrap {{ overflow-x: auto; }}
  img {{ width: 100%; height: auto; border: 1px solid #334155; border-radius: 6px; background: #ffffff; }}
  ul.findings {{ margin: 6px 0 0 0; padding-left: 20px; font-size: 13px; color: #fef3c7; }}
  ul.findings li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — 6-World Harmonic Anchored LoRA-WD &amp; 2-Stage Rocket Report</h1>
    <div class="meta">Schema: {schema_ver} | Created: {created_at} | Device: {device_s} | Elapsed: {elapsed} s</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Pre-Registered Gate Summary (S3B-G1..G5)</h2>
    <div class="gate-grid">{"".join(gate_cards)}</div>
  </section>

  {findings_html}

  {"".join(fig_blocks)}

  <section class="card">
    <h2>Execution Metadata &amp; Integrity Audit</h2>
    <div class="table-wrap"><table><tbody>{meta_rows_html}</tbody></table></div>
  </section>

  <section class="card">
    <h2>Stage 1: 6-Universe Primary Corpus, Test Targets &amp; Interpolation</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Corpus Direct</th><th>Corpus Probe</th><th>LoRA L2</th><th>Eff Rank</th><th>Test Direct</th><th>Test Probe</th><th>Interp D / P</th></tr></thead>
      <tbody>{"".join(s1_rows) or '<tr><td colspan="8">Stage 1 entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Stage 2: 0-Grad Causal Evaluation (6W × 4 Controls = 24 Causal Checks)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Match Direct</th><th>Match Probe</th><th>Rand Direct</th><th>Swap Direct</th><th>RwDeg Direct</th><th>RwER Direct</th><th>Oracle Direct</th><th>Wins</th></tr></thead>
      <tbody>{"".join(s2_rows) or '<tr><td colspan="9">Stage 2 causal evaluation entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>
</div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


def render_all_w6_lora_wd_artifacts(
    summary_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Read ``summary_path`` (strictly read-only) and emit 4 PNGs plus ``report.html`` into ``out_dir``."""
    s_path = Path(summary_path)
    if not s_path.is_file():
        raise FileNotFoundError(f"summary.json not found: {s_path}")
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError(f"summary.json root must be a JSON object, got {type(summary).__name__}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    image_paths: dict[str, Path] = {
        "01_w6_corpus_and_interpolation": plot_w6_corpus_and_interpolation(
            summary, target_dir / "01_w6_corpus_and_interpolation.png"
        ),
        "02_6w_svd_and_causal_controls": plot_6w_svd_and_causal_controls(
            summary, target_dir / "02_6w_svd_and_causal_controls.png"
        ),
        "03_reflow_pareto_and_ood_ofat": plot_reflow_pareto_and_ood_ofat(
            summary, target_dir / "03_reflow_pareto_and_ood_ofat.png"
        ),
        "04_6w_two_stage_rocket_curves": plot_6w_two_stage_rocket_curves(
            summary, target_dir / "04_6w_two_stage_rocket_curves.png"
        ),
    }
    report_path = render_w6_lora_wd_html_report(
        summary, image_paths, target_dir / "report.html"
    )
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp16_6world_lora_wd summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_path",
        type=Path,
        required=True,
        help="Path to existing exp16 summary.json (read-only).",
    )
    parser.add_argument(
        "--out-dir",
        "--output-dir",
        dest="out_dir",
        type=Path,
        required=True,
        help="Directory to write 4 PNGs and report.html.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (never modifies summary.json or checkpoints).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only 6W LoRA-WD visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_w6_lora_wd_artifacts(args.summary_path, args.out_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_6w_svd_and_causal_controls",
    "plot_6w_two_stage_rocket_curves",
    "plot_reflow_pareto_and_ood_ofat",
    "plot_w6_corpus_and_interpolation",
    "render_all_w6_lora_wd_artifacts",
    "render_w6_lora_wd_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
