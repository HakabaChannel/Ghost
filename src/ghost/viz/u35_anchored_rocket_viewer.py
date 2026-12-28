"""Phase U-3.5 Batch U3.5-C: Anchored Harmonic OutputHead + 2-Stage Rocket PoC visualization & HTML report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both full ``exp13_u35_anchored_rocket.v1`` summaries and minimal/legacy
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

_HEAD_MODE_ORDER: tuple[str, ...] = (
    "free_head",
    "anchored_qr",
    "anchored_harmonic",
)

_HEAD_MODE_LABELS: dict[str, str] = {
    "free_head": "free_head",
    "anchored_qr": "anchored_qr",
    "anchored_harmonic": "anchored_harmonic",
}

_INIT_ORDER: tuple[str, ...] = (
    "reflow_4step_matched",
    "reflow_1step_matched",
    "matched_l2_random",
    "rewired_deg",
    "zero_init",
)

_INIT_STYLES: dict[str, dict[str, Any]] = {
    "reflow_4step_matched": {"label": "Reflow-4 Matched", "color": _OI_BLUE, "linestyle": "-", "marker": "o", "linewidth": 2.3, "zorder": 5},
    "reflow_1step_matched": {"label": "Reflow-1 Matched", "color": _OI_GREEN, "linestyle": "-", "marker": "s", "linewidth": 2.0, "zorder": 4},
    "matched_l2_random": {"label": "Matched-L2 Random", "color": _OI_ORANGE, "linestyle": "--", "marker": "^", "linewidth": 1.7, "zorder": 3},
    "rewired_deg": {"label": "Rewired-Deg", "color": _OI_VERMILION, "linestyle": "-.", "marker": "v", "linewidth": 1.7, "zorder": 3},
    "zero_init": {"label": "Zero Init", "color": _OI_SLATE, "linestyle": ":", "marker": "x", "linewidth": 1.6, "zorder": 2},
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
    """Return universe names prioritizing default order, then unknown names sorted."""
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
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def _extract_corpus_direct_probe(entry: Mapping[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (direct_mean, direct_std, probe_mean, probe_std) with legacy fallbacks."""
    dm = _to_float(entry.get("mean_direct_metric"))
    ds = _to_float(entry.get("std_direct_metric"))
    pm = _to_float(entry.get("mean_probe_metric"))
    ps = _to_float(entry.get("std_probe_metric"))
    if dm is None:
        for k, sk in (("mean_val_r2", "std_val_r2"), ("mean_val_acc", "std_val_acc"), ("mean_exact_match", "std_exact_match")):
            if entry.get(k) is not None:
                dm = _to_float(entry.get(k))
                ds = _to_float(entry.get(sk))
                break
    if pm is None:
        for k, sk in (("mean_probe_r2", "std_probe_r2"), ("mean_probe_acc", "std_probe_acc"), ("mean_probe_exact_match", "std_probe_exact_match")):
            if entry.get(k) is not None:
                pm = _to_float(entry.get(k))
                ps = _to_float(entry.get(sk))
                break
    return dm, ds, pm, ps


def _ordered_head_modes(modes_map: Mapping[str, Any]) -> list[str]:
    ordered = [m for m in _HEAD_MODE_ORDER if m in modes_map]
    extras = sorted(str(k) for k in modes_map.keys() if str(k) not in _HEAD_MODE_ORDER)
    return ordered + extras


def _pick_solo_metric(solo_pu: Mapping[str, Any]) -> tuple[float | None, str]:
    """Return (solo_direct_value, label) choosing 'modular' when present, else mean across universes."""
    if "modular" in solo_pu:
        dm, _, _, _ = _extract_corpus_direct_probe(_as_map(solo_pu.get("modular")))
        if dm is not None:
            return dm, "Modular Solo Direct"
    vals: list[float] = []
    for u in _ordered_universes(solo_pu):
        dm, _, _, _ = _extract_corpus_direct_probe(_as_map(solo_pu.get(u)))
        if dm is not None:
            vals.append(dm)
    if vals:
        return sum(vals) / len(vals), "Mean Solo Direct"
    return None, "Solo Direct"


# ---------------------------------------------------------------------------
# Figure 1: Stage 1 Corpus & Stage 3 Head Basis OFAT
# ---------------------------------------------------------------------------


def plot_head_basis_ofat_and_corpus(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Stage 1 primary corpus Direct/Probe/InterpD (A) and Stage 3 3-Way Head Basis OFAT (B)."""
    out = _ensure_parent(out_path)
    s1 = _as_map(summary.get("stage1_primary"))
    corp_pu = _as_map(_as_map(s1.get("corpus_summary")).get("per_universe"))
    interp_pu = _as_map(_as_map(s1.get("interpolation")).get("per_universe"))
    s3_modes = _as_map(_as_map(summary.get("stage3_head_ofat")).get("modes"))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.6, 6.4), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.24)
    head_mode = str(summary.get("primary_head_mode", "primary"))
    title = f"Phase U-3.5: Stage 1 Primary Corpus ({head_mode}) & Stage 3 Head Basis OFAT"

    # ---- Left Panel: Stage 1 Corpus Direct vs Probe + InterpD ----
    u_corp = _ordered_universes(corp_pu)
    if not u_corp:
        _draw_placeholder(ax_l, "(A) Stage 1 Primary Corpus (Direct vs Probe)", "No stage1_primary.corpus_summary data")
    else:
        x = np.arange(len(u_corp), dtype=np.float64)
        bw = 0.34
        d_means: list[float] = []
        d_stds: list[float] = []
        p_means: list[float] = []
        p_stds: list[float] = []
        interp_xs: list[float] = []
        interp_ys: list[float] = []
        notes: list[tuple[int, str]] = []

        for idx, u in enumerate(u_corp):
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
            if f5 is not None:
                notes.append((idx, f"F_top5={_fmt_num(f5, 3)}"))
            elif sa is not None:
                notes.append((idx, f"slot={_fmt_num(sa, 3)}"))

        b1 = ax_l.bar(
            x - bw / 2,
            d_means,
            width=bw,
            yerr=d_stds,
            capsize=3,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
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
            error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            label="Frozen Probe",
            zorder=3,
        )

        if interp_xs:
            ax_l.scatter(
                interp_xs,
                interp_ys,
                marker="D",
                s=64,
                color=_OI_VERMILION,
                edgecolor="#0f172a",
                linewidth=0.8,
                zorder=6,
                label="Interp Direct (50/50)",
            )
            for ix, iy in zip(interp_xs, interp_ys):
                if iy >= 0.72:
                    y_off = -20
                    va_al = "top"
                else:
                    y_off = 12
                    va_al = "bottom"
                ax_l.annotate(
                    f"InterpD {_fmt_num(iy, 3)}",
                    (ix, iy),
                    textcoords="offset points",
                    xytext=(0, y_off),
                    ha="center",
                    va=va_al,
                    fontsize=6.4,
                    fontweight="bold",
                    color=_OI_VERMILION,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#fff7ed", "edgecolor": _OI_VERMILION, "alpha": 0.92, "linewidth": 0.6},
                    zorder=7,
                )

        for bar, mv, sv in zip(b1, d_means, d_stds):
            top = mv + sv
            ax_l.text(bar.get_x() + bar.get_width() / 2, top + 0.022, _fmt_num(mv, 3), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=_OI_DARK)
        for bar, mv, sv in zip(b2, p_means, p_stds):
            top = mv + sv
            ax_l.text(bar.get_x() + bar.get_width() / 2, top + 0.022, _fmt_num(mv, 3), ha="center", va="bottom", fontsize=6.5, color="#334155")

        for idx, ntxt in notes:
            ax_l.text(
                float(idx),
                1.14,
                ntxt,
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=_OI_GREEN,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.7},
            )

        ax_l.axhline(0.0, color="#0f172a", linewidth=0.8)
        y_min = min([-0.05] + d_means + p_means + interp_ys)
        ax_l.set_ylim(min(-0.08, y_min - 0.12), 1.32)
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([_disp_universe(u) for u in u_corp], fontsize=8.8, fontweight="bold")
        ax_l.set_ylabel("Primary Corpus Metric (R² / Acc / EM)", fontsize=9.2, fontweight="bold")
        ax_l.set_title("(A) Stage 1 Primary Corpus: Direct vs Probe & InterpD", fontsize=10.6, fontweight="bold", pad=10)
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", ncol=1)

    # ---- Right Panel: Stage 3 3-Way Head Basis OFAT ----
    modes = _ordered_head_modes(s3_modes)
    if not modes:
        _draw_placeholder(ax_r, "(B) Stage 3: 3-Way Head Basis OFAT", "No stage3_head_ofat.modes data")
    else:
        solo_vals: list[float] = []
        interp_d_vals: list[float] = []
        wd_d_vals: list[float] = []
        wd_p_vals: list[float] = []
        win_labels: list[str] = []
        solo_lbl = "Solo Direct"

        for mk in modes:
            mv = _as_map(s3_modes.get(mk))
            solo_pu = _as_map(_as_map(mv.get("solo_summary")).get("per_universe"))
            sv, sl = _pick_solo_metric(solo_pu)
            solo_lbl = sl
            solo_vals.append(sv if sv is not None else 0.0)

            im = _as_map(mv.get("interpolation"))
            idv = _to_float(im.get("five_universe_mean_interp_direct_metric"), 0.0) or 0.0
            interp_d_vals.append(idv)

            ce = _as_map(mv.get("wd_causal"))
            fmeans = _as_map(ce.get("five_universe_means"))
            wd_d_vals.append(_to_float(fmeans.get("matched_direct"), 0.0) or 0.0)
            wd_p_vals.append(_to_float(fmeans.get("matched_probe"), 0.0) or 0.0)

            dwc = _as_map(ce.get("direct_win_counts"))
            tw = dwc.get("total_wins")
            tc = dwc.get("total_comparisons")
            if tw is not None and tc is not None:
                win_labels.append(f"Wins {int(tw)}/{int(tc)}")
            else:
                win_labels.append("Wins N/A")

        xm = np.arange(len(modes), dtype=np.float64)
        bwm = 0.19
        series = [
            (solo_vals, solo_lbl, _OI_GREEN),
            (interp_d_vals, "5W Interp Direct", _OI_ORANGE),
            (wd_d_vals, "5W WD Matched Direct", _OI_BLUE),
            (wd_p_vals, "5W WD Matched Probe", _OI_SKY),
        ]
        all_v = solo_vals + interp_d_vals + wd_d_vals + wd_p_vals
        y_lo = min(-0.15, min(all_v, default=0.0) - 0.18)
        y_hi = max(1.18, max(all_v, default=1.0) + 0.24)

        for i, (vals, lbl, col) in enumerate(series):
            off = (i - 1.5) * bwm
            bars = ax_r.bar(xm + off, vals, width=bwm, color=col, edgecolor="#0f172a", linewidth=0.55, label=lbl, zorder=3)
            for bar, v in zip(bars, vals):
                va_al = "bottom" if v >= 0 else "top"
                y_txt = v + 0.02 if v >= 0 else v - 0.025
                ax_r.text(bar.get_x() + bar.get_width() / 2, y_txt, _fmt_num(v, 3), ha="center", va=va_al, fontsize=6.4, fontweight="bold" if i == 2 else "normal", color=_OI_DARK)

        for idx, wlbl in enumerate(win_labels):
            col_top = max(solo_vals[idx], interp_d_vals[idx], wd_d_vals[idx], wd_p_vals[idx], 0.0)
            ax_r.text(
                float(idx),
                col_top + 0.10,
                wlbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": _OI_BLUE, "linewidth": 0.8},
            )

        ax_r.axhline(0.0, color="#0f172a", linewidth=0.9)
        ax_r.set_ylim(y_lo, y_hi)
        ax_r.set_xticks(xm)
        ax_r.set_xticklabels([_HEAD_MODE_LABELS.get(m, m) for m in modes], fontsize=8.8, fontweight="bold")
        ax_r.set_ylabel("Metric Value", fontsize=9.2, fontweight="bold")
        ax_r.set_title("(B) Stage 3: 3-Way Head Basis OFAT (Direct vs Probe & Wins)", fontsize=10.6, fontweight="bold", pad=10)
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", ncol=2)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Stage 2 Causal Direct Plug-In & Reflow Pareto Frontier
# ---------------------------------------------------------------------------


def plot_causal_direct_and_reflow_pareto(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Stage 2 6-condition Direct Plug-In causal eval (A) and Reflow Pareto frontier (B)."""
    out = _ensure_parent(out_path)
    s2 = _as_map(summary.get("stage2_wd_reflow"))
    ce = _as_map(s2.get("causal_evaluation"))
    ce_pu = _as_map(ce.get("per_universe"))
    rf = _as_map(s2.get("reflow"))

    fig, (ax_ce, ax_par) = plt.subplots(1, 2, figsize=(15.8, 6.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25)
    title = "Phase U-3.5: 0-Grad Direct Plug-In Causal Control & Reflow 1–4 Step Pareto"

    # ---- Left Panel: 6-Condition Direct Plug-In per Universe ----
    u_ce = _ordered_universes(ce_pu)
    if not u_ce:
        _draw_placeholder(ax_ce, "(A) Stage 2: 6-Condition Direct Plug-In Causal Eval", "No stage2_wd_reflow.causal_evaluation data")
    else:
        x = np.arange(len(u_ce), dtype=np.float64)
        n_c = len(_CONDITION_ORDER)
        bw = 0.80 / n_c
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

            off = (ci - (n_c - 1) / 2.0) * bw
            bars = ax_ce.bar(
                x + off,
                means,
                width=bw,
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
                    y_lbl = max(mv + sv, mv, 0.0) + 0.04
                    ax_ce.text(bar.get_x() + bar.get_width() / 2, y_lbl, _fmt_num(mv, 2), ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=_OI_BLUE)

        # Per-universe direct win count badges
        for idx, u in enumerate(u_ce):
            dw = _as_map(_as_map(ce_pu.get(u)).get("direct_wins"))
            if dw:
                ok = sum(1 for v in dw.values() if bool(v))
                tot = len(dw)
                ax_ce.text(
                    float(idx),
                    1.14,
                    f"{ok}/{tot}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color=_OI_GREEN if ok == tot else _OI_VERMILION,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f0fdf4" if ok == tot else "#fef2f2", "edgecolor": _OI_GREEN if ok == tot else _OI_VERMILION, "linewidth": 0.65},
                )

        dwc = _as_map(ce.get("direct_win_counts"))
        pwc = _as_map(ce.get("probe_win_counts"))
        d_tot = dwc.get("total_wins")
        d_cmp = dwc.get("total_comparisons")
        p_tot = pwc.get("total_wins")
        p_cmp = pwc.get("total_comparisons")
        if d_tot is not None and d_cmp is not None:
            badge_txt = f"Direct Wins: {int(d_tot)}/{int(d_cmp)}"
            if p_tot is not None and p_cmp is not None:
                badge_txt += f" | Probe Wins: {int(p_tot)}/{int(p_cmp)}"
            ax_ce.text(
                0.50,
                0.97,
                badge_txt,
                transform=ax_ce.transAxes,
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.8},
                zorder=7,
            )

        ax_ce.axhline(0.0, color="#0f172a", linewidth=0.95, zorder=2)
        y_lo = min([-0.5] + all_vals) - 0.25
        y_hi = max(1.48, max([1.1] + all_tops) + 0.34)
        ax_ce.set_ylim(y_lo, y_hi)
        ax_ce.set_xticks(x)
        ax_ce.set_xticklabels([_disp_universe(u) for u in u_ce], fontsize=8.8, fontweight="bold")
        ax_ce.set_ylabel("0-Grad Direct Plug-In Metric", fontsize=9.2, fontweight="bold")
        ax_ce.set_title("(A) Stage 2: 6-Condition Direct Plug-In Causal Eval", fontsize=10.6, fontweight="bold", pad=10)
        ax_ce.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_ce.spines["top"].set_visible(False)
        ax_ce.spines["right"].set_visible(False)
        ax_ce.legend(loc="lower right", ncol=3, fontsize=7.0, frameon=True, facecolor="white")

    # ---- Right Panel: Reflow 1/2/4-Step vs 40-Step Teacher Pareto (Direct + Probe) ----
    steps_eval = _as_map(rf.get("student_steps_eval"))
    t_lat = _as_map(rf.get("teacher_latency"))
    t_ode_ms = _to_float(t_lat.get("pure_ode_mean_ms"))
    t_direct = _to_float(rf.get("teacher_five_universe_mean_direct_metric"))
    t_probe = _to_float(rf.get("teacher_five_universe_mean_probe_metric"))
    t_steps = _to_float(rf.get("teacher_steps"), _to_float(t_lat.get("steps")))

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
        sp = _fmt_num(sd.get("pure_ode_speedup_ratio"), 2)
        dm = _to_float(sd.get("five_universe_mean_direct_metric"))
        pm = _to_float(sd.get("five_universe_mean_probe_metric"))
        rd = _to_float(sd.get("retention_vs_teacher_direct_mean"))
        rp = _to_float(sd.get("retention_vs_teacher_probe_mean"))
        if dm is not None:
            rd_s = f"{_fmt_num(rd * 100.0, 1)}%" if rd is not None else "N/A"
            d_pts.append((ode_ms, dm, f"{st_n}-step Direct\n{_fmt_num(dm, 4)} ({rd_s})\n{sp}× ODE"))
        if pm is not None:
            rp_s = f"{_fmt_num(rp * 100.0, 1)}%" if rp is not None else "N/A"
            p_pts.append((ode_ms, pm, f"{st_n}-step Probe\n{_fmt_num(pm, 4)} ({rp_s})\n{sp}× ODE"))

    has_teacher = t_ode_ms is not None and t_ode_ms > 0.0 and (t_direct is not None or t_probe is not None)
    if not d_pts and not p_pts and not has_teacher:
        _draw_placeholder(ax_par, "(B) Reflow 1/2/4-Step vs Teacher Pareto", "No stage2_wd_reflow.reflow data")
    else:
        all_x: list[float] = [x0 for x0, _, _ in d_pts] + [x0 for x0, _, _ in p_pts]
        all_y: list[float] = [y0 for _, y0, _ in d_pts] + [y0 for _, y0, _ in p_pts]

        if d_pts:
            ax_par.plot(
                [x0 for x0, _, _ in d_pts],
                [y0 for _, y0, _ in d_pts],
                color=_OI_BLUE,
                linestyle="-",
                marker="o",
                markersize=7.5,
                linewidth=2.0,
                label="Reflow Direct",
                zorder=4,
            )
        if p_pts:
            ax_par.plot(
                [x0 for x0, _, _ in p_pts],
                [y0 for _, y0, _ in p_pts],
                color=_OI_GREEN,
                linestyle="--",
                marker="s",
                markersize=7.0,
                linewidth=2.0,
                label="Reflow Probe",
                zorder=4,
            )

        if has_teacher and t_ode_ms is not None:
            all_x.append(t_ode_ms)
            t_st_s = _fmt_num(t_steps, 0) if t_steps is not None else "?"
            if t_direct is not None:
                all_y.append(t_direct)
                ax_par.scatter([t_ode_ms], [t_direct], marker="D", s=95, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.9, zorder=6, label=f"Teacher {t_st_s}-step Direct")
                ax_par.axhline(t_direct, color=_OI_BLUE, linestyle=":", linewidth=1.1, alpha=0.6)
                ax_par.annotate(
                    f"Teacher {t_st_s}s Direct\n{_fmt_num(t_direct, 4)} (1.0×)\n{_fmt_num(t_ode_ms, 2)} ms",
                    (t_ode_ms, t_direct),
                    textcoords="offset points",
                    xytext=(-12, -38),
                    ha="right",
                    va="top",
                    fontsize=6.7,
                    color=_OI_DARK,
                    arrowprops={"arrowstyle": "-", "color": _OI_VERMILION, "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff7ed", "edgecolor": _OI_VERMILION, "linewidth": 0.8},
                )
            if t_probe is not None:
                all_y.append(t_probe)
                ax_par.scatter([t_ode_ms], [t_probe], marker="^", s=95, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.9, zorder=6, label=f"Teacher {t_st_s}-step Probe")
                ax_par.axhline(t_probe, color=_OI_GREEN, linestyle=":", linewidth=1.1, alpha=0.6)
                ax_par.annotate(
                    f"Teacher {t_st_s}s Probe\n{_fmt_num(t_probe, 4)} (1.0×)",
                    (t_ode_ms, t_probe),
                    textcoords="offset points",
                    xytext=(-12, 22),
                    ha="right",
                    va="bottom",
                    fontsize=6.7,
                    color=_OI_DARK,
                    arrowprops={"arrowstyle": "-", "color": _OI_ORANGE, "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fefce8", "edgecolor": _OI_ORANGE, "linewidth": 0.8},
                )

        # Place student labels cleanly without collisions across log-x
        p_offsets = [(-4, 22, "left"), (-16, 48, "center"), (16, 16, "left")]
        for idx, (xv, yv, lbl) in enumerate(p_pts):
            if idx < len(p_offsets):
                x_off, y_off, ha_al = p_offsets[idx]
            else:
                x_off, y_off, ha_al = (0, 22 + (idx % 2) * 20, "center")
            ax_par.annotate(
                lbl,
                (xv, yv),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha_al,
                va="bottom",
                fontsize=6.5,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "-", "color": _OI_GREEN, "lw": 0.85, "alpha": 0.8},
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.75},
                zorder=7,
            )

        d_offsets = [(-10, -18, "left"), (12, -46, "left"), (16, -16, "left")]
        for idx, (xv, yv, lbl) in enumerate(d_pts):
            if idx < len(d_offsets):
                x_off, y_off, ha_al = d_offsets[idx]
            else:
                x_off, y_off, ha_al = (0, -24 - (idx % 2) * 20, "center")
            ax_par.annotate(
                lbl,
                (xv, yv),
                textcoords="offset points",
                xytext=(x_off, y_off),
                ha=ha_al,
                va="top",
                fontsize=6.5,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "-", "color": _OI_BLUE, "lw": 0.85, "alpha": 0.8},
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "#eff6ff", "edgecolor": _OI_BLUE, "linewidth": 0.75},
                zorder=7,
            )

        y_lo = min(all_y)
        y_hi = max(all_y)
        y_span = max(y_hi - y_lo, 0.04)
        ax_par.set_ylim(y_lo - y_span * 0.72, y_hi + y_span * 0.82)
        ax_par.set_xscale("log")
        ax_par.set_xlim(min(all_x) * 0.45, max(all_x) * 2.15)
        ax_par.set_xlabel("Pure ODE Mean Latency (ms, log scale)", fontsize=9.2, fontweight="bold")
        ax_par.set_ylabel("5-Universe Mean Metric (Direct & Probe)", fontsize=9.2, fontweight="bold")
        ax_par.set_title("(B) Reflow 1/2/4-Step vs Teacher Pareto Frontier", fontsize=10.6, fontweight="bold", pad=10)
        ax_par.grid(True, which="both", linestyle="--", alpha=0.30)
        ax_par.spines["top"].set_visible(False)
        ax_par.spines["right"].set_visible(False)
        ax_par.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", ncol=2)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Track 2A Anchor-Weight OFAT & Labelless Sculpting
# ---------------------------------------------------------------------------


def plot_track2a_labelless_sculpting(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Track 2A Anchor-Weight OFAT (left) and Labelless Sculpting Direct & Probe (right)."""
    out = _ensure_parent(out_path)
    t2a = _as_map(_as_map(summary.get("stage4_rocket")).get("track2a_labelless_sculpt"))
    ofat = _as_map(t2a.get("anchor_weight_ofat"))
    by_w = _as_map(ofat.get("by_weight"))
    pu = _as_map(t2a.get("per_universe"))

    fig = plt.figure(figsize=(16.0, 6.8), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.28], wspace=0.25, hspace=0.34)
    ax_ofat = fig.add_subplot(gs[:, 0])
    ax_dir = fig.add_subplot(gs[0, 1])
    ax_prb = fig.add_subplot(gs[1, 1])

    primary_w = _to_float(t2a.get("primary_latent_anchor_weight"))
    w_tag = f"w={_fmt_num(primary_w, 1)}" if primary_w is not None else "anchored"
    title = f"Phase U-3.5: Stage 4 Track 2A Anchor-Weight OFAT & Labelless Sculpting ({w_tag})"

    # ---- Left Panel: Anchor-Weight OFAT (final_latent_drift_rms) ----
    def _w_sort_key(k: str) -> float:
        wd = _as_map(by_w.get(k))
        v = _to_float(wd.get("latent_anchor_weight"))
        if v is None:
            v = _to_float(k)
        return 999.0 if v is None else v

    w_keys = sorted(by_w.keys(), key=_w_sort_key)
    u_ofat = _ordered_universes(*[_as_map(_as_map(by_w.get(wk)).get("per_universe")) for wk in w_keys])
    if not w_keys or not u_ofat:
        _draw_placeholder(ax_ofat, "(A) Track 2A: Anchor-Weight OFAT (Latent Drift RMS)", "No anchor_weight_ofat.by_weight data")
    else:
        xo = np.arange(len(u_ofat), dtype=np.float64)
        n_w = len(w_keys)
        bwo = min(0.35, 0.76 / max(1, n_w))
        w_colors = (_OI_VERMILION, _OI_BLUE, _OI_GREEN, _OI_PURPLE)
        all_drifts: list[float] = []
        for wi, wk in enumerate(w_keys):
            wd = _as_map(by_w.get(wk))
            w_val = _to_float(wd.get("latent_anchor_weight"), _to_float(wk))
            w_pu = _as_map(wd.get("per_universe"))
            drifts = [_to_float(_as_map(w_pu.get(u)).get("final_latent_drift_rms"), 0.0) or 0.0 for u in u_ofat]
            all_drifts.extend(drifts)
            off = (wi - (n_w - 1) / 2.0) * bwo
            lbl = f"anchor w={_fmt_num(w_val, 1)}" if w_val is not None else str(wk)
            bars = ax_ofat.bar(xo + off, drifts, width=bwo, color=w_colors[wi % len(w_colors)], edgecolor="#0f172a", linewidth=0.55, label=lbl, zorder=3)
            for bar, v in zip(bars, drifts):
                ax_ofat.text(bar.get_x() + bar.get_width() / 2, v + 0.02, _fmt_num(v, 3), ha="center", va="bottom", fontsize=6.6, fontweight="bold")

        drop_w0 = _to_float(ofat.get("regression_drop_w0"))
        drop_w2 = _to_float(ofat.get("regression_drop_w2"))
        red_ratio = _to_float(ofat.get("regression_drop_reduction_ratio"))
        if drop_w0 is not None and drop_w2 is not None:
            red_str = f"-{_fmt_num(red_ratio * 100.0, 1)}%" if red_ratio is not None else "N/A"
            badge_lines = [
                "Reg. Direct Drop (w0 -> w2):",
                f"  {_fmt_num(drop_w0, 4)} -> {_fmt_num(drop_w2, 4)} ({red_str})",
            ]
            if len(w_keys) >= 2:
                m0 = _to_float(_as_map(by_w.get(w_keys[0])).get("five_universe_mean_latent_drift_rms"))
                m1 = _to_float(_as_map(by_w.get(w_keys[-1])).get("five_universe_mean_latent_drift_rms"))
                if m0 is not None and m1 is not None:
                    badge_lines.append(f"5W Mean Drift: {_fmt_num(m0, 3)} -> {_fmt_num(m1, 3)}")
            ax_ofat.text(
                0.98,
                0.97,
                "\n".join(badge_lines),
                transform=ax_ofat.transAxes,
                ha="right",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.85},
                zorder=6,
            )

        ax_ofat.set_ylim(0.0, max(1.45, max(all_drifts, default=1.0) * 1.32))
        ax_ofat.set_xticks(xo)
        ax_ofat.set_xticklabels([_disp_universe(u) for u in u_ofat], fontsize=8.8, fontweight="bold")
        ax_ofat.set_ylabel("Final Latent Drift RMS", fontsize=9.2, fontweight="bold")
        ax_ofat.set_title("(A) Track 2A: Anchor-Weight OFAT (Latent Drift RMS)", fontsize=10.6, fontweight="bold", pad=10)
        ax_ofat.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_ofat.spines["top"].set_visible(False)
        ax_ofat.spines["right"].set_visible(False)
        ax_ofat.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

    # ---- Right Panels (Top: Direct, Bottom: Probe) ----
    u_sc = _ordered_universes(pu)
    if not u_sc:
        _draw_placeholder(ax_dir, "(B) Track 2A Labelless Sculpting: Direct Plug-In", "No track2a_labelless_sculpt.per_universe data")
        _draw_placeholder(ax_prb, "(C) Track 2A Labelless Sculpting: 0-Grad Probe", "No track2a_labelless_sculpt.per_universe data")
    else:
        xs = np.arange(len(u_sc), dtype=np.float64)
        bws = 0.19

        # Direct series
        d_s0 = [_to_float(_as_map(pu.get(u)).get("reflow_4step_step0_direct"), 0.0) or 0.0 for u in u_sc]
        d_s1 = [_to_float(_as_map(pu.get(u)).get("reflow_4step_final_direct"), 0.0) or 0.0 for u in u_sc]
        d_rnd = [_to_float(_as_map(pu.get(u)).get("matched_l2_random_final_direct"), 0.0) or 0.0 for u in u_sc]
        d_rw = [_to_float(_as_map(pu.get(u)).get("rewired_deg_final_direct"), 0.0) or 0.0 for u in u_sc]

        d_series = [
            (d_s0, "Reflow-4 Step 0", _OI_SKY),
            (d_s1, "Reflow-4 Step 100", _OI_BLUE),
            (d_rnd, "Matched-L2 Rand", _OI_SLATE),
            (d_rw, "Rewired-Deg", _OI_ORANGE),
        ]
        for i, (vals, lbl, col) in enumerate(d_series):
            off = (i - 1.5) * bws
            bars = ax_dir.bar(xs + off, vals, width=bws, color=col, edgecolor="#0f172a", linewidth=0.5, label=lbl, zorder=3)
            if i in (0, 1):
                for bar, v in zip(bars, vals):
                    y_txt = max(v, 0.0) + (0.04 if i == 0 else 0.02)
                    ax_dir.text(bar.get_x() + bar.get_width() / 2, y_txt, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.5, fontweight="bold" if i == 1 else "normal", color=_OI_DARK)

        # Highlight positive discrete Direct deltas
        for idx, u in enumerate(u_sc):
            dd = _to_float(_as_map(pu.get(u)).get("reflow_4step_direct_delta"))
            if dd is not None and dd > 0.005:
                top_u = max(d_s0[idx], d_s1[idx], 0.0)
                ax_dir.text(
                    float(idx) - 0.10,
                    top_u + 0.22,
                    f"Δ={_fmt_num(dd, 3, signed=True)}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color=_OI_GREEN,
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.6},
                )

        d_all = d_s0 + d_s1 + d_rnd + d_rw
        ax_dir.axhline(0.0, color="#0f172a", linewidth=0.9)
        ax_dir.set_ylim(min(-0.25, min(d_all, default=0.0) - 0.25), max(1.22, max(d_all, default=1.0) + 0.28))
        ax_dir.set_xticks(xs)
        ax_dir.set_xticklabels([_disp_universe(u) for u in u_sc], fontsize=8.4, fontweight="bold")
        ax_dir.set_ylabel("Direct Metric", fontsize=9.0, fontweight="bold")
        ax_dir.set_title(f"(B) Labelless Sculpting ({w_tag}): Direct Plug-In", fontsize=10.2, fontweight="bold", pad=8)
        ax_dir.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_dir.spines["top"].set_visible(False)
        ax_dir.spines["right"].set_visible(False)
        ax_dir.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True, facecolor="white")

        # Probe series
        p_s0 = [_to_float(_as_map(pu.get(u)).get("reflow_4step_step0_probe"), 0.0) or 0.0 for u in u_sc]
        p_s1 = [_to_float(_as_map(pu.get(u)).get("reflow_4step_final_probe"), 0.0) or 0.0 for u in u_sc]
        p_rnd = [_to_float(_as_map(pu.get(u)).get("matched_l2_random_final_probe"), 0.0) or 0.0 for u in u_sc]
        p_rw = [_to_float(_as_map(pu.get(u)).get("rewired_deg_final_probe"), 0.0) or 0.0 for u in u_sc]

        p_series = [
            (p_s0, "Reflow-4 Step 0", _OI_SKY),
            (p_s1, "Reflow-4 Step 100", _OI_BLUE),
            (p_rnd, "Matched-L2 Rand", _OI_SLATE),
            (p_rw, "Rewired-Deg", _OI_ORANGE),
        ]
        for i, (vals, lbl, col) in enumerate(p_series):
            off = (i - 1.5) * bws
            bars = ax_prb.bar(xs + off, vals, width=bws, color=col, edgecolor="#0f172a", linewidth=0.5, label=lbl, zorder=3)
            if i in (0, 1):
                for bar, v in zip(bars, vals):
                    y_txt = max(v, 0.0) + (0.035 if i == 0 else 0.018)
                    ax_prb.text(bar.get_x() + bar.get_width() / 2, y_txt, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.5, fontweight="bold" if i == 1 else "normal", color=_OI_DARK)

        for idx, u in enumerate(u_sc):
            pd = _to_float(_as_map(pu.get(u)).get("reflow_4step_probe_delta"))
            if pd is not None and pd > 0.01:
                top_u = max(p_s0[idx], p_s1[idx], 0.0)
                ax_prb.text(
                    float(idx) - 0.10,
                    top_u + 0.15,
                    f"Δ={_fmt_num(pd, 3, signed=True)}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color=_OI_GREEN,
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "#f0fdf4", "edgecolor": _OI_GREEN, "linewidth": 0.6},
                )

        p_all = p_s0 + p_s1 + p_rnd + p_rw
        ax_prb.axhline(0.0, color="#0f172a", linewidth=0.9)
        ax_prb.set_ylim(min(-0.05, min(p_all, default=0.0) - 0.08), max(1.18, max(p_all, default=1.0) + 0.20))
        ax_prb.set_xticks(xs)
        ax_prb.set_xticklabels([_disp_universe(u) for u in u_sc], fontsize=8.4, fontweight="bold")
        ax_prb.set_ylabel("Frozen Probe Metric", fontsize=9.0, fontweight="bold")
        ax_prb.set_title(f"(C) Labelless Sculpting ({w_tag}): 0-Grad Probe", fontsize=10.2, fontweight="bold", pad=8)
        ax_prb.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax_prb.spines["top"].set_visible(False)
        ax_prb.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Stage 4 Track 2B Supervised Rocket Learning Curves (2x3 GridSpec)
# ---------------------------------------------------------------------------


def plot_track2b_supervised_rocket_curves(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 2x3 GridSpec of per-universe Track 2B trajectories (5 panels) + final Step-100 summary (6th)."""
    out = _ensure_parent(out_path)
    t2b = _as_map(_as_map(summary.get("stage4_rocket")).get("track2b_supervised_ttt"))
    pu = _as_map(t2b.get("per_universe"))
    u_list = _ordered_universes(pu)
    final_step = _to_float(t2b.get("final_step"), 100.0)
    final_step_int = int(final_step) if final_step is not None else 100

    fig = plt.figure(figsize=(16.2, 9.6), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 3, figure=fig, wspace=0.24, hspace=0.34)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
    title = f"Phase U-3.5: Stage 4 Track 2B Supervised Rocket Curves (Steps 0 -> {final_step_int})"

    if not u_list:
        for i, ax in enumerate(axes):
            _draw_placeholder(ax, f"Panel {i + 1}", "No track2b_supervised_ttt.per_universe data")
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    legend_handles: dict[str, Any] = {}
    for idx in range(5):
        ax = axes[idx]
        if idx >= len(u_list):
            ax.set_axis_off()
            continue
        u = u_list[idx]
        ud = _as_map(pu.get(u))
        inits = _as_map(ud.get("inits"))
        sd = _as_map(ud.get("summary_deltas"))

        init_keys = [k for k in _INIT_ORDER if k in inits] + sorted(k for k in inits.keys() if k not in _INIT_ORDER)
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
            st_cfg = _INIT_STYLES.get(ik, {"label": ik, "color": _OI_PURPLE, "linestyle": "-", "marker": "o", "linewidth": 1.6, "zorder": 3})
            (line,) = ax.plot(
                xs,
                ys,
                color=st_cfg["color"],
                linestyle=st_cfg["linestyle"],
                marker=st_cfg["marker"],
                markersize=5.2,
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
                fontsize=7.2,
                fontweight="bold",
                color=_OI_BLUE,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#eff6ff", "edgecolor": _OI_BLUE, "linewidth": 0.75},
            )

        ax.axhline(0.0, color="#0f172a", linewidth=0.75, alpha=0.55)
        y_lo = min(-0.08, min(all_y, default=0.0) - 0.14)
        y_hi = max(1.08, max(all_y, default=1.0) + 0.12)
        ax.set_ylim(y_lo, y_hi)
        if all_x:
            ax.set_xticks(sorted(set(all_x)))
        ax.set_xlabel("TTT Step", fontsize=8.6, fontweight="bold")
        ax.set_ylabel("Direct Metric", fontsize=8.6, fontweight="bold")
        ax.set_title(f"({chr(65 + idx)}) {_disp_universe(u)}", fontsize=10.4, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- 6th Panel: Final Step Direct Comparison + F_top5 & Right-Censored Speedup ----
    ax6 = axes[5]
    xf = np.arange(len(u_list), dtype=np.float64)
    bwf = 0.19
    comp_specs = [
        ("reflow4_final_direct", "Reflow-4", _OI_BLUE),
        ("reflow1_final_direct", "Reflow-1", _OI_GREEN),
        ("matched_l2_random_final_direct", "Matched-L2 Rand", _OI_ORANGE),
        ("rewired_deg_final_direct", "Rewired-Deg", _OI_VERMILION),
    ]
    all_fin: list[float] = []
    censored_universes: list[str] = []
    f_top5_notes: list[str] = []

    for u in u_list:
        sd = _as_map(_as_map(pu.get(u)).get("summary_deltas"))
        if sd.get("matched_l2_random_step_to_match_reflow4_mid") is None or sd.get("rewired_deg_step_to_match_reflow4_mid") is None:
            censored_universes.append(_disp_universe(u))
        f0 = _to_float(sd.get("reflow4_step0_f_top5"))
        f1 = _to_float(sd.get("reflow4_final_f_top5"))
        if f0 is not None and f1 is not None:
            f_top5_notes.append(f"{_disp_universe(u)} F_top5: {_fmt_num(f0, 3)} -> {_fmt_num(f1, 3)}")

    for i, (key, lbl, col) in enumerate(comp_specs):
        vals = [_to_float(_as_map(_as_map(pu.get(u)).get("summary_deltas")).get(key), 0.0) or 0.0 for u in u_list]
        all_fin.extend(vals)
        off = (i - 1.5) * bwf
        bars = ax6.bar(xf + off, vals, width=bwf, color=col, edgecolor="#0f172a", linewidth=0.5, label=lbl, zorder=3)
        if i in (0, 1):
            for bar, v in zip(bars, vals):
                y_txt = max(v, 0.0) + (0.060 if i == 0 else 0.012)
                ax6.text(bar.get_x() + bar.get_width() / 2, y_txt, _fmt_num(v, 2), ha="center", va="bottom", fontsize=5.3, fontweight="bold" if i == 0 else "normal", color=_OI_DARK)

    note_lines: list[str] = list(f_top5_notes)
    if censored_universes:
        note_lines.append(f"Speedup >=2.0x (right-censored @ {final_step_int}s):")
        note_lines.append("  " + ", ".join(censored_universes))
    if note_lines:
        ax6.text(
            0.03,
            0.97,
            "\n".join(note_lines),
            transform=ax6.transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
            color=_OI_DARK,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbeb", "edgecolor": _OI_ORANGE, "linewidth": 0.75},
            zorder=6,
        )

    ax6.axhline(0.0, color="#0f172a", linewidth=0.8)
    ax6.set_ylim(min(-0.05, min(all_fin, default=0.0) - 0.08), max(1.32, max(all_fin, default=1.0) + 0.38))
    ax6.set_xticks(xf)
    ax6.set_xticklabels([_disp_universe(u) for u in u_list], fontsize=8.2, fontweight="bold")
    ax6.set_ylabel(f"Step-{final_step_int} Direct Metric", fontsize=8.6, fontweight="bold")
    ax6.set_title(f"(F) Final Step-{final_step_int} Direct & Diagnostics", fontsize=10.4, fontweight="bold", pad=8)
    ax6.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax6.spines["top"].set_visible(False)
    ax6.spines["right"].set_visible(False)
    ax6.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=6.8, frameon=True, facecolor="white", ncol=4)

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
# Dynamic Findings & Caveats Builder
# ---------------------------------------------------------------------------


def _build_dynamic_findings(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Build honest findings & caveats dynamically from ``summary`` (zero hardcoded run metrics)."""
    items: list[tuple[str, str]] = []

    gate_eval = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(gate_eval.get("gates"))
    details = _as_map(gate_eval.get("details"))
    if gates:
        failed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "FAIL"]
        passed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "PASS"]
        overall = str(gate_eval.get("overall_status", "N/A"))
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
                    "All recorded gates passed.",
                )
            )

    # Anchor overlap caveat
    s1 = _as_map(summary.get("stage1_primary"))
    ov = _as_map(s1.get("test_vs_corpus_anchor_overlap"))
    ov_mean = _to_float(ov.get("overall_mean_overlap_ratio"))
    ov_max = _to_float(ov.get("overall_max_overlap_ratio"))
    if ov_mean is not None or ov_max is not None:
        items.append(
            (
                "Test vs Corpus Ghost Anchor Overlap",
                f"Mean anchor overlap is {_fmt_num((ov_mean or 0.0) * 100.0, 2)}% "
                f"(max {_fmt_num((ov_max or 0.0) * 100.0, 2)}%), reflecting shared ghost_pool sampling "
                "while train/probe/eval splits remain disjoint.",
            )
        )

    # Modular min_post_t90 & F_top5 boundary
    corp_pu = _as_map(_as_map(s1.get("corpus_summary")).get("per_universe"))
    for u in _ordered_universes(corp_pu):
        ud = _as_map(corp_pu.get(u))
        f5 = _to_float(ud.get("mean_f_top5"))
        min_post = _to_float(ud.get("min_post_t90_val_acc"))
        mean_t90 = _to_float(ud.get("mean_t90"))
        if f5 is not None or min_post is not None:
            items.append(
                (
                    f"Corpus Phase Stability ({html.escape(u)})",
                    f"mean F_top5={_fmt_num(f5, 4)}, mean_t90={_fmt_num(mean_t90, 1)}, "
                    f"min_post_t90_val_acc={_fmt_num(min_post, 4)} (post-T90 oscillations remain on discrete grokking).",
                )
            )

    # Track 2A mild continuous drop & anchor reduction
    t2a = _as_map(_as_map(summary.get("stage4_rocket")).get("track2a_labelless_sculpt"))
    ofat = _as_map(t2a.get("anchor_weight_ofat"))
    drop_w0 = _to_float(ofat.get("regression_drop_w0"))
    drop_w2 = _to_float(ofat.get("regression_drop_w2"))
    red_r = _to_float(ofat.get("regression_drop_reduction_ratio"))
    if drop_w0 is not None and drop_w2 is not None:
        items.append(
            (
                "Track 2A Labelless Latent Anchor Trade-off",
                f"Latent anchoring reduced regression direct drop from {_fmt_num(drop_w0, 4)} (w=0) "
                f"to {_fmt_num(drop_w2, 4)} (w=2, -{_fmt_num((red_r or 0.0) * 100.0, 1)}%), "
                "though a mild negative direct delta remains on near-ceiling continuous worlds.",
            )
        )

    # Track 2B right-censored speedup caveat
    t2b = _as_map(_as_map(summary.get("stage4_rocket")).get("track2b_supervised_ttt"))
    t2b_pu = _as_map(t2b.get("per_universe"))
    fin_step = _fmt(t2b.get("final_step"), 0)
    censored = [
        u
        for u in _ordered_universes(t2b_pu)
        if _as_map(_as_map(t2b_pu.get(u)).get("summary_deltas")).get("matched_l2_random_step_to_match_reflow4_mid") is None
        or _as_map(_as_map(t2b_pu.get(u)).get("summary_deltas")).get("rewired_deg_step_to_match_reflow4_mid") is None
    ]
    if censored:
        items.append(
            (
                "Track 2B Right-Censored Speedup",
                f"On {html.escape(', '.join(censored))}, baseline init(s) did not reach Reflow-4 mid-step score within "
                f"{fin_step} TTT steps (speedup reported as right-censored >=2.0x lower bound).",
            )
        )

    # Roundtrip & frozen immutability check
    s2 = _as_map(summary.get("stage2_wd_reflow"))
    t_rt = _as_map(s2.get("teacher_checkpoint_roundtrip"))
    s_rt = _as_map(_as_map(s2.get("reflow")).get("student_checkpoint_roundtrip"))
    max_frz = _to_float(_as_map(s1.get("corpus_summary")).get("max_frozen_non_lora_diff"))
    if t_rt or s_rt or max_frz is not None:
        items.append(
            (
                "Serialization & Backbone/Head Immutability",
                f"Teacher v3 roundtrip exact={_fmt(t_rt.get('exact_roundtrip'))} "
                f"(max_abs_diff={_fmt_num(t_rt.get('max_abs_diff'), 6)}); "
                f"Student v3 roundtrip exact={_fmt(s_rt.get('exact_roundtrip'))} "
                f"(max_abs_diff={_fmt_num(s_rt.get('max_abs_diff'), 6)}); "
                f"corpus frozen_non_lora_max_abs_diff={_fmt_num(max_frz, 6)}.",
            )
        )

    return items


# ---------------------------------------------------------------------------
# Standalone Base64 HTML Report
# ---------------------------------------------------------------------------


def render_u35_anchored_rocket_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    output_html: str | Path,
) -> Path:
    """Render a standalone single-file HTML report embedding all 4 PNGs as base64."""
    out = _ensure_parent(output_html)

    gate_eval = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(gate_eval.get("gates"))
    details = _as_map(gate_eval.get("details"))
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
    ce = _as_map(s2.get("causal_evaluation"))
    ce_pu = _as_map(ce.get("per_universe"))
    rf = _as_map(s2.get("reflow"))
    t_rt = _as_map(s2.get("teacher_checkpoint_roundtrip"))
    s_rt = _as_map(rf.get("student_checkpoint_roundtrip"))
    s3_modes = _as_map(_as_map(summary.get("stage3_head_ofat")).get("modes"))
    s4 = _as_map(summary.get("stage4_rocket"))
    t2a = _as_map(s4.get("track2a_labelless_sculpt"))
    t2a_ofat = _as_map(t2a.get("anchor_weight_ofat"))
    t2a_pu = _as_map(t2a.get("per_universe"))
    t2b = _as_map(s4.get("track2b_supervised_ttt"))
    t2b_pu = _as_map(t2b.get("per_universe"))

    # Executive KPI Cards
    fmeans = _as_map(ce.get("five_universe_means"))
    dwc = _as_map(ce.get("direct_win_counts"))
    pwc = _as_map(ce.get("probe_win_counts"))
    s1_step1 = _as_map(_as_map(rf.get("student_steps_eval")).get("step_1"))
    s1_ret = _to_float(s1_step1.get("retention_vs_teacher_direct_mean"))
    s1_sp = _to_float(s1_step1.get("pure_ode_speedup_ratio"))
    red_ratio = _to_float(t2a_ofat.get("regression_drop_reduction_ratio"))
    mod_sd = _as_map(_as_map(t2b_pu.get("modular")).get("summary_deltas"))
    dyck_sd = _as_map(_as_map(t2b_pu.get("dyck")).get("summary_deltas"))
    overall_status = str(gate_eval.get("overall_status", "N/A"))

    kpi_cards = [
        ("Overall Gate", f"{_status_badge(overall_status)}", f"{_fmt(gate_eval.get('n_passed'), 0)}/{_fmt(gate_eval.get('n_total'), 0)} gates passed"),
        ("5W Causal Direct / Probe", f"{_fmt_num(fmeans.get('matched_direct'), 4)} / {_fmt_num(fmeans.get('matched_probe'), 4)}", f"Wins: Direct {_fmt(dwc.get('total_wins'), 0)}/{_fmt(dwc.get('total_comparisons'), 0)} | Probe {_fmt(pwc.get('total_wins'), 0)}/{_fmt(pwc.get('total_comparisons'), 0)}"),
        ("1-Step Reflow", f"{_fmt_num(s1_sp, 2)}× ODE", f"Direct ret: {_fmt_num(s1_ret * 100.0, 1) if s1_ret is not None else 'N/A'}% ({_fmt_num(s1_step1.get('five_universe_mean_direct_metric'), 4)})"),
        ("Track 2A Drift Cut", f"-{_fmt_num(red_ratio * 100.0, 1) if red_ratio is not None else 'N/A'}%", f"Reg drop: {_fmt_num(t2a_ofat.get('regression_drop_w0'), 4)} -> {_fmt_num(t2a_ofat.get('regression_drop_w2'), 4)}"),
        ("Track 2B Modular / Dyck", f"{_fmt_num(mod_sd.get('reflow4_final_direct'), 3)} / {_fmt_num(dyck_sd.get('reflow4_final_direct'), 3)}", f"Step 0: {_fmt_num(mod_sd.get('reflow4_step0_direct'), 3)} / {_fmt_num(dyck_sd.get('reflow4_step0_direct'), 3)}"),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    # Gate Cards
    gate_cards: list[str] = []
    for gk in sorted(gates.keys()):
        st = _gate_status(gates.get(gk))
        det = _as_map(details.get(gk))
        det_pairs = [f"{html.escape(str(k))}={_fmt(v, 4)}" for k, v in sorted(det.items())]
        gate_cards.append(
            f'<div class="gate-card">'
            f'<div class="gate-head"><strong>{html.escape(str(gk))}</strong> {_status_badge(st)}</div>'
            f'<div class="gate-det">{"; ".join(det_pairs) or "—"}</div>'
            f'</div>'
        )
    if not gate_cards:
        gate_cards.append('<div class="gate-card"><div class="gate-head"><strong>Gates</strong> <span class="badge info">N/A</span></div><div class="gate-det">No gate_evaluation data present.</div></div>')

    # Findings
    findings = _build_dynamic_findings(summary)
    findings_html = ""
    if findings:
        lis = "".join(f"<li><strong>{html.escape(h)}:</strong> {b}</li>" for h, b in findings)
        findings_html = (
            '<section class="card warn-card">'
            "<h2>Honest Scientific Caveats, Gate Audit &amp; Boundary Notes</h2>"
            f'<ul class="findings">{lis}</ul></section>'
        )

    # Metadata table
    meta_rows = [
        ("Experiment / Schema", f"{html.escape(str(summary.get('experiment', 'N/A')))} / {html.escape(str(summary.get('schema_version', 'legacy/minimal')))}"),
        ("Primary Head Mode / Scale Rule", f"<code>{html.escape(str(summary.get('primary_head_mode', 'N/A')))}</code> | <code>{html.escape(str(summary.get('shape_ratio_scale_rule', 'N/A')))}</code>"),
        ("Device / AMP / Eval Precision", f"{html.escape(str(runtime.get('device', 'N/A')))} | amp={html.escape(str(runtime.get('amp_dtype', 'N/A')))} | eval_fp32={_fmt(runtime.get('bf16_eval_fp32'))}"),
        ("Elapsed Time / Mode", f"{_fmt_num(summary.get('elapsed_seconds'), 2)} s | mode={html.escape(str(summary.get('mode', 'N/A')))}"),
        ("Backbone Fingerprint (SHA-256)", f"<code>{html.escape(str(summary.get('canonical_backbone_fingerprint_sha256', 'N/A'))[:24])}...</code>"),
        ("Trainable Params / Layer Groups", f"{_fmt(summary.get('trainable_param_count'), 0)} | groups={_fmt(summary.get('n_layer_groups'), 0)}"),
        ("Resume Telemetry", f"enabled={_fmt(resume.get('resume_enabled'))} | corpus={_fmt(resume.get('trained_primary_corpus_count'), 0)}/{_fmt(resume.get('resumed_primary_corpus_count'), 0)} | test={_fmt(resume.get('trained_primary_test_count'), 0)}/{_fmt(resume.get('resumed_primary_test_count'), 0)} | ofat={_fmt(resume.get('trained_ofat_count'), 0)}/{_fmt(resume.get('resumed_ofat_count'), 0)}"),
        ("Anchor Overlap (test vs corpus)", f"mean={_fmt_num(ov.get('overall_mean_overlap_ratio'), 4)} | max={_fmt_num(ov.get('overall_max_overlap_ratio'), 4)}"),
        ("AST Self-Check", f"pass={_fmt(ast_chk.get('pass'))} | inv1_pass={_fmt(ast_chk.get('inv1_pass'))} | bare_assert={_fmt(ast_chk.get('bare_assert_count'), 0)} | script_bare_assert={_fmt(ast_chk.get('script_bare_assert_count'), 0)}"),
        ("Teacher / Student v3 Roundtrip", f"teacher={_fmt(t_rt.get('exact_roundtrip'))} (diff={_fmt_num(t_rt.get('max_abs_diff'), 6)}) | student={_fmt(s_rt.get('exact_roundtrip'))} (diff={_fmt_num(s_rt.get('max_abs_diff'), 6)})"),
        ("Frozen Non-LoRA Max |Δ|", f"corpus={_fmt_num(corp_sum.get('max_frozen_non_lora_diff'), 6)} | track2a={_fmt_num(t2a.get('max_frozen_non_lora_diff'), 6)}"),
    ]
    meta_rows_html = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in meta_rows)

    # Stage 1 Table
    u_all = _ordered_universes(corp_pu, test_pu, ce_pu, t2a_pu, t2b_pu)
    s1_rows: list[str] = []
    for u in u_all:
        cd = _as_map(corp_pu.get(u))
        td = _as_map(test_pu.get(u))
        id_m = _to_float(_as_map(_as_map(interp_pu.get(u)).get("interp_direct_metric")).get("mean"))
        ip_m = _to_float(_as_map(_as_map(interp_pu.get(u)).get("interp_probe_metric")).get("mean"))
        cdm, cds, cpm, cps = _extract_corpus_direct_probe(cd)
        tdm, tds, tpm, tps = _extract_corpus_direct_probe(td)
        extra_bits: list[str] = []
        if cd.get("mean_f_top5") is not None:
            extra_bits.append(f"F5={_fmt_num(cd.get('mean_f_top5'), 3)}")
        if cd.get("min_post_t90_val_acc") is not None:
            extra_bits.append(f"minT90={_fmt_num(cd.get('min_post_t90_val_acc'), 3)}")
        if cd.get("mean_slot_acc") is not None:
            extra_bits.append(f"slot={_fmt_num(cd.get('mean_slot_acc'), 4)}")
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
            f"<td>{', '.join(extra_bits) or '—'}</td>"
            "</tr>"
        )

    # Stage 2 Causal Table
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

    # Stage 2 Reflow Table
    rf_rows: list[str] = []
    t_lat = _as_map(rf.get("teacher_latency"))
    if t_lat:
        rf_rows.append(
            "<tr>"
            f"<td>Teacher ({_fmt(rf.get('teacher_steps'), 0)}-step, CFG)</td>"
            f"<td>{_fmt(t_lat.get('net_forward_nfe'), 0)}</td>"
            f"<td>{_fmt_num(t_lat.get('pure_ode_mean_ms'), 2)}</td>"
            "<td>1.00×</td>"
            f"<td>{_fmt_num(rf.get('teacher_five_universe_mean_direct_metric'), 4)}</td>"
            "<td>100.0%</td>"
            f"<td>{_fmt_num(rf.get('teacher_five_universe_mean_probe_metric'), 4)}</td>"
            "<td>100.0%</td>"
            "</tr>"
        )
    steps_eval = _as_map(rf.get("student_steps_eval"))
    for sk in sorted(steps_eval.keys(), key=lambda k: (_to_float(_as_map(steps_eval.get(k)).get("steps"), 999) or 999)):
        sd = _as_map(steps_eval.get(sk))
        sl = _as_map(sd.get("latency"))
        rd = _to_float(sd.get("retention_vs_teacher_direct_mean"))
        rp = _to_float(sd.get("retention_vs_teacher_probe_mean"))
        rf_rows.append(
            "<tr>"
            f"<td>Student ({_fmt(sd.get('steps'), 0)}-step)</td>"
            f"<td>{_fmt(sl.get('net_forward_nfe'), 0)}</td>"
            f"<td>{_fmt_num(sl.get('pure_ode_mean_ms'), 2)}</td>"
            f"<td>{_fmt_num(sd.get('pure_ode_speedup_ratio'), 2)}×</td>"
            f"<td>{_fmt_num(sd.get('five_universe_mean_direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(rd * 100.0, 1) + '%' if rd is not None else 'N/A'}</td>"
            f"<td>{_fmt_num(sd.get('five_universe_mean_probe_metric'), 4)}</td>"
            f"<td>{_fmt_num(rp * 100.0, 1) + '%' if rp is not None else 'N/A'}</td>"
            "</tr>"
        )

    # Stage 3 Head OFAT Table
    s3_rows: list[str] = []
    for mk in _ordered_head_modes(s3_modes):
        mv = _as_map(s3_modes.get(mk))
        solo_val, _ = _pick_solo_metric(_as_map(_as_map(mv.get("solo_summary")).get("per_universe")))
        id_m = _to_float(_as_map(mv.get("interpolation")).get("five_universe_mean_interp_direct_metric"))
        ce_m = _as_map(mv.get("wd_causal"))
        fm = _as_map(ce_m.get("five_universe_means"))
        dwc_m = _as_map(ce_m.get("direct_win_counts"))
        pwc_m = _as_map(ce_m.get("probe_win_counts"))
        s3_rows.append(
            "<tr>"
            f"<td><code>{html.escape(mk)}</code></td>"
            f"<td>{_fmt_num(solo_val, 4)}</td>"
            f"<td>{_fmt_num(id_m, 4)}</td>"
            f"<td>{_fmt_num(fm.get('matched_direct'), 4)}</td>"
            f"<td>{_fmt_num(fm.get('matched_probe'), 4)}</td>"
            f"<td>{_fmt(dwc_m.get('total_wins'), 0)}/{_fmt(dwc_m.get('total_comparisons'), 0)}</td>"
            f"<td>{_fmt(pwc_m.get('total_wins'), 0)}/{_fmt(pwc_m.get('total_comparisons'), 0)}</td>"
            "</tr>"
        )

    # Stage 4 Track 2A & 2B Table
    s4_rows: list[str] = []
    for u in _ordered_universes(t2a_pu, t2b_pu):
        ua = _as_map(t2a_pu.get(u))
        ub = _as_map(_as_map(t2b_pu.get(u)).get("summary_deltas"))
        s4_rows.append(
            "<tr>"
            f"<td><code>{html.escape(u)}</code></td>"
            f"<td>{_fmt_num(ua.get('reflow_4step_step0_direct'), 4)} -> {_fmt_num(ua.get('reflow_4step_final_direct'), 4)}</td>"
            f"<td>{_fmt_num(ua.get('reflow_4step_step0_probe'), 4)} -> {_fmt_num(ua.get('reflow_4step_final_probe'), 4)}</td>"
            f"<td>{_fmt_num(ub.get('reflow4_step0_direct'), 4)} -> {_fmt_num(ub.get('reflow4_final_direct'), 4)}</td>"
            f"<td>{_fmt_num(ub.get('reflow1_final_direct'), 4)}</td>"
            f"<td>{_fmt_num(ub.get('matched_l2_random_final_direct'), 4)}</td>"
            f"<td>{_fmt_num(ub.get('rewired_deg_final_direct'), 4)}</td>"
            "</tr>"
        )

    # Embed 4 PNG figures
    fig_specs = [
        ("01_head_basis_ofat_and_corpus", "Figure 1 — Stage 1 Primary Corpus & Stage 3 3-Way Head Basis OFAT"),
        ("02_causal_direct_and_reflow_pareto", "Figure 2 — Stage 2 0-Grad Direct Plug-In Causal Eval & Reflow 1–4 Step Pareto"),
        ("03_track2a_labelless_sculpting", "Figure 3 — Stage 4 Track 2A Anchor-Weight OFAT & Labelless Sculpting"),
        ("04_track2b_supervised_rocket_curves", "Figure 4 — Stage 4 Track 2B 2-Stage Rocket Supervised TTT Learning Curves"),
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
    amp_s = html.escape(str(runtime.get("amp_dtype", "N/A")))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — Phase U-3.5: Anchored Harmonic Head &amp; 2-Stage Rocket Report</title>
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
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 1050px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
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
    <h1>Project Ghost — Phase U-3.5: Anchored Harmonic OutputHead &amp; 2-Stage Rocket PoC</h1>
    <div class="meta">Schema: {schema_ver} | Created: {created_at} | Device: {device_s} ({amp_s}) | Elapsed: {elapsed} s</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Gate Summary (U35B-G1..G6)</h2>
    <div class="gate-grid">{"".join(gate_cards)}</div>
  </section>

  {findings_html}

  {"".join(fig_blocks)}

  <div class="grid-2">
    <section class="card">
      <h2>Execution Metadata &amp; Integrity Audit</h2>
      <div class="table-wrap"><table><tbody>{meta_rows_html}</tbody></table></div>
    </section>

    <section class="card">
      <h2>Stage 3: 3-Way Head Basis OFAT</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Head Mode</th><th>Solo Direct</th><th>5W InterpD</th><th>5W Match Direct</th><th>5W Match Probe</th><th>Direct Wins</th><th>Probe Wins</th></tr></thead>
        <tbody>{"".join(s3_rows) or '<tr><td colspan="7">Stage 3 head OFAT entries unavailable.</td></tr>'}</tbody>
      </table></div>
      <h2 style="margin-top:16px;">Stage 2: Reflow Distillation Summary</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th><th>NFE</th><th>ODE (ms)</th><th>Speedup</th><th>Mean Direct</th><th>D Ret</th><th>Mean Probe</th><th>P Ret</th></tr></thead>
        <tbody>{"".join(rf_rows) or '<tr><td colspan="8">Reflow entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>
  </div>

  <section class="card">
    <h2>Stage 1: Primary Corpus, Test Targets &amp; Weight Interpolation</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Corpus Direct</th><th>Corpus Probe</th><th>LoRA L2</th><th>Eff Rank</th><th>Test Direct</th><th>Test Probe</th><th>Interp D / P</th><th>Notes</th></tr></thead>
      <tbody>{"".join(s1_rows) or '<tr><td colspan="9">Stage 1 entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Stage 2: 0-Grad Causal Evaluation (Direct Plug-In vs Controls)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Match Direct</th><th>Match Probe</th><th>Rand Direct</th><th>Swap Direct</th><th>RwDeg Direct</th><th>RwER Direct</th><th>Oracle Direct</th><th>Wins</th></tr></thead>
      <tbody>{"".join(s2_rows) or '<tr><td colspan="9">Stage 2 causal evaluation entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Stage 4: 2-Stage Rocket (Track 2A Labelless &amp; Track 2B Supervised TTT)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>T2A R4 Direct (0->100)</th><th>T2A R4 Probe (0->100)</th><th>T2B R4 Direct (0->100)</th><th>T2B R1 Final</th><th>T2B Rand Final</th><th>T2B RwDeg Final</th></tr></thead>
      <tbody>{"".join(s4_rows) or '<tr><td colspan="7">Stage 4 rocket entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>
</div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Orchestrator & Read-Only CLI
# ---------------------------------------------------------------------------


def render_all_u35_anchored_rocket_artifacts(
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
        "01_head_basis_ofat_and_corpus": plot_head_basis_ofat_and_corpus(
            summary, target_dir / "01_head_basis_ofat_and_corpus.png"
        ),
        "02_causal_direct_and_reflow_pareto": plot_causal_direct_and_reflow_pareto(
            summary, target_dir / "02_causal_direct_and_reflow_pareto.png"
        ),
        "03_track2a_labelless_sculpting": plot_track2a_labelless_sculpting(
            summary, target_dir / "03_track2a_labelless_sculpting.png"
        ),
        "04_track2b_supervised_rocket_curves": plot_track2b_supervised_rocket_curves(
            summary, target_dir / "04_track2b_supervised_rocket_curves.png"
        ),
    }
    report_path = render_u35_anchored_rocket_html_report(summary, image_paths, target_dir / "report.html")
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp13_u35_anchored_rocket summary.json (read-only)."
    )
    parser.add_argument(
        "--summary",
        "--summary-path",
        dest="summary_path",
        type=Path,
        required=True,
        help="Path to existing summary.json (read-only).",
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
        help="Explicit read-only rendering flag (this CLI never modifies summary.json or checkpoints).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only Phase U-3.5 visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_u35_anchored_rocket_artifacts(args.summary_path, args.out_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
