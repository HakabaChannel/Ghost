"""Phase U-3 Batch U3-C: 5-World Fixed-Basis LoRA Weight Diffusion visualization & HTML report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both full ``exp12_u3_5world_wd.v1`` summaries and minimal/legacy payloads
gracefully (R-7).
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
_OI_YELLOW = "#F0E442"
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

_MODE_COLORS: tuple[str, ...] = (_OI_ORANGE, _OI_SKY, _OI_BLUE, _OI_GREEN, _OI_PURPLE)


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
    return fv if math.isfinite(fv) else default


def _ordered_universes(*mappings: Mapping[str, Any]) -> list[str]:
    """Return universe names prioritizing default order, then any unknown names sorted."""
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
        fontsize=9.5,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def _extract_primary_probe(entry: Mapping[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (primary_mean, primary_std, probe_mean, probe_std) across regression/classification schemas."""
    prim = _to_float(entry.get("mean_val_r2"))
    prim_std = _to_float(entry.get("std_val_r2"))
    if prim is None:
        prim = _to_float(entry.get("mean_val_acc"))
        prim_std = _to_float(entry.get("std_val_acc"))
    if prim is None:
        prim = _to_float(entry.get("mean_exact_match"))
        prim_std = _to_float(entry.get("std_exact_match"))
    if prim is None:
        prim = _to_float(entry.get("mean_primary_metric"))
        prim_std = _to_float(entry.get("std_primary_metric"))

    probe = _to_float(entry.get("mean_probe_r2"))
    probe_std = _to_float(entry.get("std_probe_r2"))
    if probe is None:
        probe = _to_float(entry.get("mean_probe_acc"))
        probe_std = _to_float(entry.get("std_probe_acc"))
    if probe is None:
        probe = _to_float(entry.get("mean_probe_exact_match"))
        probe_std = _to_float(entry.get("std_probe_exact_match"))
    if probe is None:
        probe = _to_float(entry.get("mean_probe_metric"))
        probe_std = _to_float(entry.get("std_probe_metric"))

    return prim, prim_std, probe, probe_std


def _build_dynamic_findings(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Build honest findings & caveats dynamically from ``summary`` (zero hardcoded run metrics)."""
    items: list[tuple[str, str]] = []

    gate_eval = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(gate_eval.get("gates"))
    details = _as_map(gate_eval.get("details"))
    if gates:
        failed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "FAIL"]
        passed_gates = [str(gk) for gk, gv in sorted(gates.items()) if _gate_status(gv) == "PASS"]
        if failed_gates:
            fail_reasons: list[str] = []
            for gk in failed_gates:
                d = _as_map(details.get(gk))
                false_keys = [str(k) for k, v in sorted(d.items()) if v is False]
                if false_keys:
                    fail_reasons.append(f"{gk}: {', '.join(false_keys)}")
                else:
                    fail_reasons.append(gk)
            items.append(
                (
                    f"Gate Verdict: {len(passed_gates)}/{len(gates)} PASS ({html.escape(str(gate_eval.get('overall_status', 'PARTIAL')))})",
                    "Failed check(s): " + html.escape("; ".join(fail_reasons)) + ".",
                )
            )
        else:
            items.append(
                (
                    f"Gate Verdict: {len(passed_gates)}/{len(gates)} PASS ({html.escape(str(gate_eval.get('overall_status', 'PASS')))})",
                    "All recorded gates passed.",
                )
            )

    # Corpus quality details (e.g., spectral concentration / variance)
    corp_pu = _as_map(_as_map(summary.get("corpus_summary")).get("per_universe"))
    for u in _ordered_universes(corp_pu):
        ud = _as_map(corp_pu.get(u))
        f5 = _to_float(ud.get("mean_f_top5"))
        if f5 is not None and f5 < 0.70:
            items.append(
                (
                    f"Spectral Concentration ({html.escape(u)})",
                    f"Corpus mean F_top5 is {_fmt_num(f5, 4)} (std {_fmt_num(ud.get('std_f_top5'), 4)}).",
                )
            )

    # Direct vs Probe gap caveat (P-6)
    ce_pu = _as_map(_as_map(summary.get("causal_evaluation")).get("per_universe"))
    neg_gap_worlds: list[str] = []
    for u in _ordered_universes(ce_pu):
        conds = _as_map(_as_map(ce_pu.get(u)).get("conditions"))
        m = _as_map(conds.get("matched"))
        pm = _to_float(_as_map(m.get("probe_metric")).get("mean"))
        dm = _to_float(_as_map(m.get("direct_metric")).get("mean"))
        if pm is not None and dm is not None and dm < pm - 0.05:
            neg_gap_worlds.append(f"{u} (probe={_fmt_num(pm, 3)}, direct={_fmt_num(dm, 3)})")
    if neg_gap_worlds:
        items.append(
            (
                "Probe vs Reference-Head Direct Gap (P-6 Caveat)",
                "0-grad frozen linear probe scores diverge substantially from direct reference OutputHead plug-in on "
                + html.escape(", ".join(neg_gap_worlds))
                + ". Direct head evaluation is sensitive to latent basis rotation/gauge ambiguity.",
            )
        )

    # Normalization OFAT dynamic summary
    norm_modes = _as_map(_as_map(summary.get("ofat_normalization")).get("modes"))
    if len(norm_modes) >= 2:
        ranked = sorted(
            [
                (
                    str(mk),
                    _to_float(_as_map(mv).get("min_retention_ratio")),
                    _to_float(_as_map(mv).get("five_universe_mean_matched_probe")),
                    _to_float(_as_map(mv).get("direction_l2_ratio")),
                )
                for mk, mv in norm_modes.items()
            ],
            key=lambda t: (t[2] if t[2] is not None else -1e9),
            reverse=True,
        )
        best = ranked[0]
        worst = ranked[-1]
        items.append(
            (
                "Normalization OFAT Comparison",
                f"Highest mean matched probe: {html.escape(best[0])} "
                f"(probe={_fmt_num(best[2], 4)}, min_ret={_fmt_num(best[1], 4)}, dir_l2_ratio={_fmt_num(best[3], 3)}); "
                f"lowest: {html.escape(worst[0])} "
                f"(probe={_fmt_num(worst[2], 4)}, min_ret={_fmt_num(worst[1], 4)}, dir_l2_ratio={_fmt_num(worst[3], 3)}).",
            )
        )

    # Reflow dynamic summary
    rf = _as_map(summary.get("reflow_distillation"))
    steps_eval = _as_map(rf.get("student_steps_eval"))
    if steps_eval:
        s_parts: list[str] = []
        for sk in sorted(steps_eval.keys(), key=lambda k: _to_float(_as_map(steps_eval.get(k)).get("steps"), 999) or 999):
            sd = _as_map(steps_eval.get(sk))
            st_n = _fmt(sd.get("steps"), 0)
            pr = _fmt_num(sd.get("five_universe_mean_probe_metric"), 4)
            ret = _to_float(sd.get("retention_vs_teacher_mean"))
            ret_s = f"{_fmt_num(ret * 100.0, 2)}%" if ret is not None else "N/A"
            sp = _fmt_num(sd.get("pure_ode_speedup_ratio"), 2)
            s_parts.append(f"{st_n}-step: probe={pr} ({ret_s}, {sp}x pure ODE)")
        items.append(("Reflow Distillation Summary", html.escape("; ".join(s_parts)) + "."))

    # Anchor overlap note
    ov = _as_map(summary.get("test_vs_corpus_anchor_overlap"))
    ov_max = _to_float(ov.get("overall_max_overlap_ratio"))
    ov_mean = _to_float(ov.get("overall_mean_overlap_ratio"))
    if ov_max is not None or ov_mean is not None:
        items.append(
            (
                "Anchor Overlap Audit (P-2)",
                f"Test-vs-corpus Ghost anchor overlap: mean={_fmt_num(ov_mean, 4)}, max={_fmt_num(ov_max, 4)}.",
            )
        )

    return items


# ---------------------------------------------------------------------------
# Figure 1: Corpus Quality & Normalization OFAT
# ---------------------------------------------------------------------------


def plot_corpus_and_normalization_ofat(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot corpus quality/raw L2 (left stacked) and normalization OFAT comparison (right stacked)."""
    out = _ensure_parent(out_path)
    corp_pu = _as_map(_as_map(summary.get("corpus_summary")).get("per_universe"))
    ofat_norm = _as_map(summary.get("ofat_normalization"))
    raw_l2_map = _as_map(ofat_norm.get("raw_lora_l2_by_universe"))
    norm_modes = _as_map(ofat_norm.get("modes"))

    fig = plt.figure(figsize=(15.6, 8.8), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], height_ratios=[1.15, 0.95], hspace=0.44, wspace=0.28)
    ax_q = fig.add_subplot(gs[0, 0])
    ax_l2 = fig.add_subplot(gs[1, 0])
    ax_ret = fig.add_subplot(gs[0, 1])
    ax_sum = fig.add_subplot(gs[1, 1])

    title = "Phase U-3: Corpus Quality, Raw LoRA Scale Balance & Normalization OFAT"

    # ---- Top-Left: Corpus Primary & Probe Metrics ----
    u_corp = _ordered_universes(corp_pu)
    if not u_corp:
        _draw_placeholder(ax_q, "(A) Corpus Primary & Probe Quality", "No corpus_summary.per_universe data")
    else:
        prims, prim_errs, probes, probe_errs = [], [], [], []
        for u in u_corp:
            p_m, p_s, pr_m, pr_s = _extract_primary_probe(_as_map(corp_pu.get(u)))
            prims.append(0.0 if p_m is None else p_m)
            prim_errs.append(0.0 if p_s is None else p_s)
            probes.append(0.0 if pr_m is None else pr_m)
            probe_errs.append(0.0 if pr_s is None else pr_s)
        x = np.arange(len(u_corp), dtype=np.float64)
        bw = 0.36
        b1 = ax_q.bar(x - bw / 2, prims, width=bw, yerr=prim_errs, capsize=3, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="Primary (R² / Acc / EM)")
        b2 = ax_q.bar(x + bw / 2, probes, width=bw, yerr=probe_errs, capsize=3, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.55, label="Frozen Probe Metric")
        for bar, v, err in zip(list(b1) + list(b2), prims + probes, prim_errs + probe_errs):
            ax_q.text(
                bar.get_x() + bar.get_width() / 2,
                max(0.0, v) + max(0.0, err) + 0.020,
                _fmt_num(v, 3),
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0,
                bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": "none", "pad": 0.3},
            )
        n_total = _as_map(summary.get("corpus_summary")).get("n_total_trunks")
        n_lbl = f" (n={_fmt(n_total, 0)})" if n_total is not None else ""
        ax_q.set_ylim(0.0, max(1.18, max(prims + probes, default=1.0) + 0.16))
        ax_q.set_xticks(x)
        ax_q.set_xticklabels([_disp_universe(u) for u in u_corp], fontsize=8.3, fontweight="bold")
        ax_q.set_ylabel("Score", fontsize=9.0, fontweight="bold")
        ax_q.set_title(f"(A) Corpus Quality per Universe{n_lbl}", fontsize=10.6, fontweight="bold", pad=8)
        ax_q.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        ax_q.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

    # ---- Bottom-Left: Raw LoRA L2 & Cross-Domain Ratio ----
    u_l2 = _ordered_universes(raw_l2_map) if raw_l2_map else u_corp
    l2_vals: list[float] = []
    if u_l2:
        for u in u_l2:
            v = _to_float(raw_l2_map.get(u))
            if v is None:
                v = _to_float(_as_map(corp_pu.get(u)).get("mean_final_lora_l2"))
            l2_vals.append(0.0 if v is None else v)

    if not u_l2 or not any(v > 0.0 for v in l2_vals):
        _draw_placeholder(ax_l2, "(B) Raw LoRA L2 Norm Balance", "No raw_lora_l2_by_universe data")
    else:
        pos_vals = [v for v in l2_vals if v > 0.0]
        min_l2 = min(pos_vals)
        ratio = _to_float(ofat_norm.get("raw_cross_domain_l2_ratio"))
        if ratio is None:
            ratio = max(pos_vals) / min_l2
        x = np.arange(len(u_l2), dtype=np.float64)
        bar_cols = [_OI_VERMILION if (v / min_l2) > 2.0 else _OI_GREEN for v in l2_vals]
        bars = ax_l2.bar(x, l2_vals, width=0.58, color=bar_cols, edgecolor="#0f172a", linewidth=0.55)
        ax_l2.axhline(min_l2 * 2.0, color="#dc2626", linestyle="--", linewidth=1.3, label=f"2.0× min ({_fmt_num(min_l2 * 2.0, 2)})")
        for bar, v in zip(bars, l2_vals):
            ax_l2.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(l2_vals) * 0.03,
                f"{_fmt_num(v, 2)}\n({_fmt_num(v / min_l2, 2)}×)",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=_OI_DARK,
                bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.8},
                zorder=5,
            )
        ax_l2.set_ylim(0.0, max(l2_vals) * 1.32)
        ax_l2.set_xticks(x)
        ax_l2.set_xticklabels([_disp_universe(u) for u in u_l2], fontsize=8.3, fontweight="bold")
        ax_l2.set_ylabel("Raw LoRA L2 Norm", fontsize=9.0, fontweight="bold")
        ax_l2.set_title(f"(B) Raw LoRA L2 Balance (max/min ratio = {_fmt_num(ratio, 2)}×)", fontsize=10.6, fontweight="bold", pad=8)
        ax_l2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_l2.spines["top"].set_visible(False)
        ax_l2.spines["right"].set_visible(False)
        ax_l2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    # ---- Top-Right: OFAT-1 Normalization Mode SVD Retention per Universe ----
    preferred_modes = ("coord_zscore", "layer_group_rms", "norm_decoupled_group")
    mode_keys = [m for m in preferred_modes if m in norm_modes] + sorted(m for m in norm_modes.keys() if m not in preferred_modes)
    if not mode_keys:
        _draw_placeholder(ax_ret, "(C) OFAT-1: SVD Retention by Normalization Mode", "No ofat_normalization.modes data")
        _draw_placeholder(ax_sum, "(D) OFAT-1: Mode-Level Summary Metrics", "No ofat_normalization.modes data")
    else:
        u_ret = _ordered_universes(*[_as_map(_as_map(norm_modes.get(m)).get("svd_retention_ratio_by_universe")) for m in mode_keys])
        if not u_ret:
            _draw_placeholder(ax_ret, "(C) OFAT-1: SVD Retention by Normalization Mode", "No svd_retention_ratio_by_universe data")
        else:
            x = np.arange(len(u_ret), dtype=np.float64)
            n_m = len(mode_keys)
            bw = min(0.26, 0.78 / max(1, n_m))
            for i, mk in enumerate(mode_keys):
                ret_map = _as_map(_as_map(norm_modes.get(mk)).get("svd_retention_ratio_by_universe"))
                vals = [(_to_float(ret_map.get(u), 0.0) or 0.0) * 100.0 for u in u_ret]
                offset = (i - (n_m - 1) / 2.0) * bw
                col = _MODE_COLORS[i % len(_MODE_COLORS)]
                bars = ax_ret.bar(x + offset, vals, width=bw, color=col, edgecolor="#0f172a", linewidth=0.5, label=mk)
                for bar, v in zip(bars, vals):
                    ax_ret.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 1.5,
                        f"{_fmt_num(v, 0)}%",
                        ha="center",
                        va="bottom",
                        fontsize=6.1,
                        rotation=0,
                    )
            ax_ret.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Gate ≥ 90%")
            ax_ret.set_ylim(0.0, 120.0)
            ax_ret.set_xticks(x)
            ax_ret.set_xticklabels([_disp_universe(u) for u in u_ret], fontsize=8.3, fontweight="bold")
            ax_ret.set_ylabel("SVD Retention (%)", fontsize=9.0, fontweight="bold")
            ax_ret.set_title("(C) OFAT-1: Per-Universe SVD Retention by Normalization Mode", fontsize=10.6, fontweight="bold", pad=8)
            ax_ret.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_ret.spines["top"].set_visible(False)
            ax_ret.spines["right"].set_visible(False)
            ax_ret.legend(loc="lower center", ncol=min(4, n_m + 1), fontsize=7.0, frameon=True, facecolor="white", bbox_to_anchor=(0.5, -0.30))

        # ---- Bottom-Right: Mode-Level Summary Bars (Matched Probe, Min Retention, Dir L2 Ratio) ----
        xm = np.arange(len(mode_keys), dtype=np.float64)
        bwm = 0.25
        m_probe = [_to_float(_as_map(norm_modes.get(mk)).get("five_universe_mean_matched_probe"), 0.0) or 0.0 for mk in mode_keys]
        m_ret = [_to_float(_as_map(norm_modes.get(mk)).get("min_retention_ratio"), 0.0) or 0.0 for mk in mode_keys]
        m_dir = [_to_float(_as_map(norm_modes.get(mk)).get("direction_l2_ratio"), 0.0) or 0.0 for mk in mode_keys]

        b_p = ax_sum.bar(xm - bwm / 2, m_probe, width=bwm, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="Mean Matched Probe")
        b_r = ax_sum.bar(xm + bwm / 2, m_ret, width=bwm, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.55, label="Min SVD Retention")
        for bar, v in zip(list(b_p) + list(b_r), m_probe + m_ret):
            ax_sum.text(bar.get_x() + bar.get_width() / 2, max(0.0, v) + 0.025, _fmt_num(v, 3), ha="center", va="bottom", fontsize=7.0, fontweight="bold")

        # Annotate direction_l2_ratio cleanly above each mode pair
        for i, dr in enumerate(m_dir):
            top_y = max(m_probe[i], m_ret[i], 0.0) + 0.12
            ax_sum.text(
                i,
                top_y,
                f"dir_L2_ratio = {_fmt_num(dr, 2)}×",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )

        ax_sum.set_ylim(0.0, max(1.22, max(m_probe + m_ret, default=0.9) + 0.30))
        ax_sum.set_xticks(xm)
        ax_sum.set_xticklabels(mode_keys, fontsize=8.0, fontweight="bold")
        ax_sum.set_ylabel("Ratio / Score", fontsize=9.0, fontweight="bold")
        ax_sum.set_title("(D) OFAT-1: Mode Summary (Probe, Min Retention & Direction L2 Ratio)", fontsize=10.6, fontweight="bold", pad=8)
        ax_sum.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_sum.spines["top"].set_visible(False)
        ax_sum.spines["right"].set_visible(False)
        ax_sum.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Causal Evaluation (Per-Universe Independent Axes) & Direct Gap
# ---------------------------------------------------------------------------


def plot_five_world_causal_and_direct_gap(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 6-condition causal bars on independent per-universe y-axes + Probe vs Direct gap."""
    out = _ensure_parent(out_path)
    ce = _as_map(summary.get("causal_evaluation"))
    pu = _as_map(ce.get("per_universe"))
    universes = _ordered_universes(pu)

    if not universes:
        fig, ax = plt.subplots(figsize=(12.0, 5.5), dpi=160)
        fig.patch.set_facecolor("white")
        _draw_placeholder(ax, "Causal Evaluation & Probe vs Direct Gap", "No causal_evaluation.per_universe data")
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    n_u = len(universes)
    fig = plt.figure(figsize=(max(13.5, 3.25 * n_u), 9.4), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, n_u, figure=fig, height_ratios=[1.22, 0.92], hspace=0.45, wspace=0.34)

    # ---- Top Row: Independent Subplots per Universe ----
    for idx, u in enumerate(universes):
        ax = fig.add_subplot(gs[0, idx])
        ud = _as_map(pu.get(u))
        conds = _as_map(ud.get("conditions"))
        present_conds = [c for c in _CONDITION_ORDER if c in conds]
        if not present_conds:
            _draw_placeholder(ax, _disp_universe(u), "No condition data")
            continue

        means = [_to_float(_as_map(_as_map(conds.get(c)).get("probe_metric")).get("mean"), 0.0) or 0.0 for c in present_conds]
        stds = [_to_float(_as_map(_as_map(conds.get(c)).get("probe_metric")).get("std"), 0.0) or 0.0 for c in present_conds]

        # Decide whether Oracle dwarfs the other conditions so Matched vs controls remain legible
        non_oracle = [(c, m, s) for c, m, s in zip(present_conds, means, stds) if c != "supervised_oracle"]
        oracle_entry = next(((m, s) for c, m, s in zip(present_conds, means, stds) if c == "supervised_oracle"), None)
        max_non = max((m + s for _, m, s in non_oracle), default=0.0)
        separate_oracle = (
            oracle_entry is not None
            and len(non_oracle) >= 2
            and oracle_entry[0] > max(0.35, max_non * 2.15)
        )

        plot_items = non_oracle if separate_oracle else list(zip(present_conds, means, stds))
        p_keys = [t[0] for t in plot_items]
        p_means = [t[1] for t in plot_items]
        p_stds = [t[2] for t in plot_items]
        p_cols = [_CONDITION_COLORS.get(c, _OI_SLATE) for c in p_keys]
        xp = np.arange(len(p_keys), dtype=np.float64)

        bars = ax.bar(xp, p_means, width=0.66, yerr=p_stds, capsize=2.5, color=p_cols, edgecolor="#0f172a", linewidth=0.5, error_kw={"lw": 0.9, "ecolor": "#334155"})

        # Independent y-axis zoom for crisp contrast
        lo = min(m - s for m, s in zip(p_means, p_stds))
        hi = max(m + s for m, s in zip(p_means, p_stds))
        span = max(hi - lo, 1e-4)
        if lo > 0.75 and span < 0.25:
            ymin = max(0.0, lo - span * 0.45)
            ymax = min(1.03, hi + span * 0.55)
            if ymax - ymin < 0.01:
                ymin = max(0.0, lo - 0.005)
                ymax = hi + 0.006
            # Set baseline carefully so bar fills are readable
            ax.set_ylim(ymin, ymax)
            label_digits = 4 if span < 0.02 else 3
        else:
            ymin = min(0.0, lo - span * 0.12)
            ymax = hi + max(span * 0.34, 0.05)
            if ymin == 0.0 and ymax > 1.0 and hi <= 1.02:
                ymax = 1.18
            ax.set_ylim(ymin, ymax)
            label_digits = 3

        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
        for bar, m, s in zip(bars, p_means, p_stds):
            y_txt = (m + s + y_range * 0.028) if m >= 0 else (m - s - y_range * 0.06)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_txt,
                _fmt_num(m, label_digits),
                ha="center",
                va="bottom" if m >= 0 else "top",
                fontsize=6.0,
                fontweight="bold",
                color=_OI_DARK,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 0.2},
            )

        if separate_oracle and oracle_entry is not None:
            ax.text(
                0.97,
                0.96,
                f"Oracle ref:\n{_fmt_num(oracle_entry[0], 3)}±{_fmt_num(oracle_entry[1], 3)}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.6,
                fontweight="bold",
                color="#166534",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#dcfce7", "edgecolor": "#86efac"},
            )

        wins = _as_map(ud.get("causal_wins"))
        if wins:
            w_ok = sum(1 for v in wins.values() if bool(v))
            w_tot = len(wins)
            badge_bg = "#dcfce7" if w_ok == w_tot else "#fef3c7"
            badge_fg = "#166534" if w_ok == w_tot else "#92400e"
            ax.text(
                0.03,
                0.96,
                f"wins {w_ok}/{w_tot}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                fontweight="bold",
                color=badge_fg,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": badge_bg, "edgecolor": badge_fg, "linewidth": 0.7},
            )

        p_name = str(ud.get("probe_metric_name", "probe_metric"))
        ax.set_xticks(xp)
        ax.set_xticklabels([_CONDITION_LABELS.get(c, c) for c in p_keys], fontsize=7.0, rotation=28, ha="right")
        ax.set_title(f"{_disp_universe(u)}\n({p_name})", fontsize=9.8, fontweight="bold", pad=8)
        if idx == 0:
            ax.set_ylabel("0-Grad Probe Metric", fontsize=9.0, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- Bottom Row: Matched Probe vs Matched Direct (Reference OutputHead) Gap ----
    ax_gap = fig.add_subplot(gs[1, :])
    probe_m, probe_s, direct_m, direct_s = [], [], [], []
    for u in universes:
        m_cond = _as_map(_as_map(_as_map(pu.get(u)).get("conditions")).get("matched"))
        pm = _as_map(m_cond.get("probe_metric"))
        dm = _as_map(m_cond.get("direct_metric"))
        probe_m.append(_to_float(pm.get("mean"), 0.0) or 0.0)
        probe_s.append(_to_float(pm.get("std"), 0.0) or 0.0)
        direct_m.append(_to_float(dm.get("mean"), 0.0) or 0.0)
        direct_s.append(_to_float(dm.get("std"), 0.0) or 0.0)

    xg = np.arange(n_u, dtype=np.float64)
    bwg = 0.34
    bp = ax_gap.bar(xg - bwg / 2, probe_m, width=bwg, yerr=probe_s, capsize=3, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="Matched Frozen Linear Probe (0-grad)")
    bd = ax_gap.bar(xg + bwg / 2, direct_m, width=bwg, yerr=direct_s, capsize=3, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.55, label="Matched Direct Reference OutputHead")
    ax_gap.axhline(0.0, color="#0f172a", linewidth=0.9)

    all_y = [m + s for m, s in zip(probe_m + direct_m, probe_s + direct_s)] + [m - s for m, s in zip(probe_m + direct_m, probe_s + direct_s)]
    y_lo = min(0.0, min(all_y, default=0.0))
    y_hi = max(1.0, max(all_y, default=1.0))
    g_span = max(y_hi - y_lo, 0.2)
    ax_gap.set_ylim(y_lo - g_span * 0.22, y_hi + g_span * 0.26)

    for i in range(n_u):
        p_val, p_err = probe_m[i], probe_s[i]
        d_val, d_err = direct_m[i], direct_s[i]
        gap = d_val - p_val
        ax_gap.text(
            bp[i].get_x() + bp[i].get_width() / 2,
            (p_val + p_err + g_span * 0.03) if p_val >= 0 else (p_val - p_err - g_span * 0.04),
            _fmt_num(p_val, 3),
            ha="center",
            va="bottom" if p_val >= 0 else "top",
            fontsize=7.3,
            fontweight="bold",
            color=_OI_BLUE,
        )
        ax_gap.text(
            bd[i].get_x() + bd[i].get_width() / 2,
            (d_val + d_err + g_span * 0.03) if d_val >= 0 else (d_val - d_err - g_span * 0.04),
            _fmt_num(d_val, 3),
            ha="center",
            va="bottom" if d_val >= 0 else "top",
            fontsize=7.3,
            fontweight="bold",
            color=_OI_VERMILION,
        )
        ax_gap.text(
            i,
            ax_gap.get_ylim()[1] - g_span * 0.05,
            f"Δ={_fmt_num(gap, 3, signed=True)}",
            ha="center",
            va="top",
            fontsize=7.1,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    n_neg_gap = sum(1 for p_v, d_v in zip(probe_m, direct_m) if d_v < p_v - 0.05)
    mean_probe = float(np.mean(probe_m))
    mean_direct = float(np.mean(direct_m))
    caveat_txt = (
        f"Mean Probe={_fmt_num(mean_probe, 4)} vs Direct={_fmt_num(mean_direct, 4)}"
        + (f" | P-6 Caveat: {n_neg_gap}/{n_u} universes show large negative direct−probe gap" if n_neg_gap > 0 else "")
    )
    ax_gap.set_title(f"(Bottom) Matched Probe vs Direct Reference OutputHead Gap — {caveat_txt}", fontsize=10.5, fontweight="bold", pad=8)
    ax_gap.set_xticks(xg)
    ax_gap.set_xticklabels([_disp_universe(u) for u in universes], fontsize=8.8, fontweight="bold")
    ax_gap.set_ylabel("Metric Value", fontsize=9.0, fontweight="bold")
    ax_gap.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_gap.spines["top"].set_visible(False)
    ax_gap.spines["right"].set_visible(False)
    ax_gap.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    wc = _as_map(ce.get("win_counts"))
    wc_txt = ""
    if wc:
        tot_w = sum(int(v) for v in wc.values() if isinstance(v, (int, float)))
        wc_txt = f" | Total causal wins: {tot_w}/{len(wc) * n_u}"
    fig.suptitle(f"Phase U-3: 6-Condition 0-Grad Causal Evaluation (Independent Y-Axes){wc_txt}", fontsize=13.2, fontweight="bold", y=0.985)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: OFAT-3 Clamped CFG & OFAT-2 cond_ood_decay_scale Diagnostics
# ---------------------------------------------------------------------------


def plot_cfg_and_ood_ofat_diagnostics(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot OFAT-3 clamped CFG curves (left stacked) and OFAT-2 OOD decay gates (right stacked)."""
    out = _ensure_parent(out_path)
    ofat_cfg = _as_map(summary.get("ofat_clamped_cfg"))
    cfg_results = _as_map(ofat_cfg.get("results"))
    ofat_ood = _as_map(summary.get("ofat_cond_ood_decay"))
    ext_ood = _as_map(ofat_ood.get("extreme_ood_comparison"))
    rw_ood = _as_map(ofat_ood.get("rewired_comparison"))

    fig = plt.figure(figsize=(15.6, 8.8), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.28)
    ax_cfg = fig.add_subplot(gs[0, 0])
    ax_cfg_u = fig.add_subplot(gs[1, 0])
    ax_ext = fig.add_subplot(gs[0, 1])
    ax_rw = fig.add_subplot(gs[1, 1])

    title = "Phase U-3: OFAT-3 Clamped CFG & OFAT-2 cond_ood_decay_scale Diagnostics"

    # ---- Top-Left: Clamped CFG mean probe_metric vs guidance_scale ----
    clip_modes = [str(m) for m in _as_list(ofat_cfg.get("clip_modes")) if str(m) in cfg_results]
    if not clip_modes:
        clip_modes = sorted(str(k) for k in cfg_results.keys())

    if not clip_modes:
        _draw_placeholder(ax_cfg, "(A) OFAT-3: Clamped CFG Mean Probe", "No ofat_clamped_cfg.results data")
        _draw_placeholder(ax_cfg_u, "(B) OFAT-3: Per-Universe w Sensitivity", "No ofat_clamped_cfg.results data")
    else:
        # Gather all (mode, w) points
        series_map: dict[str, list[tuple[float, float]]] = {}
        for cm in clip_modes:
            cm_res = _as_map(cfg_results.get(cm))
            pts: list[tuple[float, float]] = []
            for wk, wv in cm_res.items():
                wd = _as_map(wv)
                ws = _to_float(wd.get("guidance_scale"))
                if ws is None and str(wk).startswith("w_"):
                    ws = _to_float(str(wk)[2:])
                pm = _to_float(wd.get("five_universe_mean_probe_metric"))
                if ws is not None and pm is not None:
                    pts.append((ws, pm))
            pts.sort(key=lambda t: t[0])
            series_map[cm] = pts

        # Compute max_abs_diff between first two modes
        max_diff: float | None = None
        if len(clip_modes) >= 2:
            d0 = dict(series_map[clip_modes[0]])
            d1 = dict(series_map[clip_modes[1]])
            common_w = sorted(set(d0.keys()) & set(d1.keys()))
            if common_w:
                max_diff = max(abs(d0[w] - d1[w]) for w in common_w)

        styles = [
            {"color": _OI_BLUE, "linestyle": "-", "linewidth": 3.0, "marker": "o", "markersize": 8.0, "markerfacecolor": _OI_BLUE, "zorder": 3},
            {"color": _OI_VERMILION, "linestyle": "--", "linewidth": 2.0, "marker": "D", "markersize": 9.5, "markerfacecolor": "none", "markeredgewidth": 2.0, "zorder": 5},
            {"color": _OI_GREEN, "linestyle": ":", "linewidth": 2.0, "marker": "^", "markersize": 7.5, "markerfacecolor": _OI_GREEN, "zorder": 4},
        ]
        all_ws: list[float] = []
        all_pms: list[float] = []
        for i, cm in enumerate(clip_modes):
            pts = series_map.get(cm, [])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_ws.extend(xs)
            all_pms.extend(ys)
            st = styles[i % len(styles)]
            ax_cfg.plot(xs, ys, label=cm, **st)

        if all_pms:
            p_lo, p_hi = min(all_pms), max(all_pms)
            p_span = max(p_hi - p_lo, 0.005)
            ax_cfg.set_ylim(p_lo - p_span * 0.45, p_hi + p_span * 0.55)
            # Label points from first mode cleanly
            for w_v, p_v in series_map.get(clip_modes[0], []):
                ax_cfg.annotate(
                    _fmt_num(p_v, 4),
                    (w_v, p_v),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color=_OI_DARK,
                )
        if all_ws:
            ax_cfg.set_xticks(sorted(set(all_ws)))
            ax_cfg.set_xlim(min(all_ws) - 0.08, max(all_ws) + 0.08)
        if max_diff is not None:
            ax_cfg.text(
                0.98,
                0.06,
                f"max |Δ| ({clip_modes[0]} vs {clip_modes[1]}) = {_fmt_num(max_diff, 6)}",
                transform=ax_cfg.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.3,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )
        ax_cfg.set_xlabel("guidance_scale (w)", fontsize=9.0, fontweight="bold")
        ax_cfg.set_ylabel("Mean 0-Grad Probe Metric", fontsize=9.0, fontweight="bold")
        ax_cfg.set_title("(A) OFAT-3: Clamped CFG Sweep (Coincident Lines Distinguishable)", fontsize=10.4, fontweight="bold", pad=8)
        ax_cfg.grid(True, linestyle="--", alpha=0.35)
        ax_cfg.spines["top"].set_visible(False)
        ax_cfg.spines["right"].set_visible(False)
        ax_cfg.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

        # ---- Bottom-Left: Per-Universe w Sensitivity (Δ probe vs baseline w) ----
        primary_cm = clip_modes[0]
        cm_res = _as_map(cfg_results.get(primary_cm))
        w_entries: list[tuple[float, Mapping[str, Any]]] = []
        for wk, wv in cm_res.items():
            wd = _as_map(wv)
            ws = _to_float(wd.get("guidance_scale"))
            if ws is None and str(wk).startswith("w_"):
                ws = _to_float(str(wk)[2:])
            if ws is not None:
                w_entries.append((ws, _as_map(wd.get("per_universe_probe_metric"))))
        w_entries.sort(key=lambda t: t[0])

        if len(w_entries) >= 2:
            base_w, base_map = w_entries[0]
            u_cfg = _ordered_universes(*[m for _, m in w_entries])
            xu = np.arange(len(u_cfg), dtype=np.float64)
            other_ws = w_entries[1:]
            bwc = min(0.32, 0.72 / max(1, len(other_ws)))
            for j, (wv, wm) in enumerate(other_ws):
                deltas = [(_to_float(wm.get(u), 0.0) or 0.0) - (_to_float(base_map.get(u), 0.0) or 0.0) for u in u_cfg]
                off = (j - (len(other_ws) - 1) / 2.0) * bwc
                bars = ax_cfg_u.bar(xu + off, deltas, width=bwc, color=_MODE_COLORS[j % len(_MODE_COLORS)], edgecolor="#0f172a", linewidth=0.5, label=f"w={_fmt_num(wv, 1)} − w={_fmt_num(base_w, 1)}")
                for bar, d in zip(bars, deltas):
                    ax_cfg_u.text(
                        bar.get_x() + bar.get_width() / 2,
                        d + (0.0012 if d >= 0 else -0.0012),
                        _fmt_num(d, 3, signed=True),
                        ha="center",
                        va="bottom" if d >= 0 else "top",
                        fontsize=6.1,
                    )
            all_d = [(_to_float(wm.get(u), 0.0) or 0.0) - (_to_float(base_map.get(u), 0.0) or 0.0) for _, wm in other_ws for u in u_cfg]
            d_lo = min(-0.005, min(all_d, default=0.0))
            d_hi = max(0.005, max(all_d, default=0.0))
            d_span = max(d_hi - d_lo, 0.01)
            ax_cfg_u.set_ylim(d_lo - d_span * 0.25, d_hi + d_span * 0.30)
            ax_cfg_u.axhline(0.0, color="#0f172a", linewidth=0.8)
            ax_cfg_u.set_xticks(xu)
            ax_cfg_u.set_xticklabels([_disp_universe(u) for u in u_cfg], fontsize=8.3, fontweight="bold")
            ax_cfg_u.set_ylabel("Δ Probe Metric", fontsize=9.0, fontweight="bold")
            ax_cfg_u.set_title(f"(B) Per-Universe CFG Sensitivity ({primary_cm}, vs w={_fmt_num(base_w, 1)})", fontsize=10.4, fontweight="bold", pad=8)
            ax_cfg_u.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_cfg_u.spines["top"].set_visible(False)
            ax_cfg_u.spines["right"].set_visible(False)
            ax_cfg_u.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")
        else:
            _draw_placeholder(ax_cfg_u, "(B) Per-Universe CFG Sensitivity", "Need ≥2 guidance_scale values")

    # ---- Top-Right: OFAT-2 Extreme OOD Gate (OFF vs ON) ----
    u_ext = _ordered_universes(ext_ood)
    if not u_ext:
        _draw_placeholder(ax_ext, "(C) OFAT-2: Extreme OOD Gate (OFF vs ON)", "No extreme_ood_comparison data")
    else:
        g_off = [_to_float(_as_map(ext_ood.get(u)).get("ood_gate_off"), 0.0) or 0.0 for u in u_ext]
        g_on = [_to_float(_as_map(ext_ood.get(u)).get("ood_gate_on"), 0.0) or 0.0 for u in u_ext]
        xe = np.arange(len(u_ext), dtype=np.float64)
        bwe = 0.34
        b_off = ax_ext.bar(xe - bwe / 2, g_off, width=bwe, color=_OI_SLATE, edgecolor="#0f172a", linewidth=0.55, label="ood_gate (decay OFF)")
        b_on = ax_ext.bar(xe + bwe / 2, g_on, width=bwe, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.55, label="ood_gate (decay ON)")
        for bar, v in zip(list(b_off) + list(b_on), g_off + g_on):
            ax_ext.text(bar.get_x() + bar.get_width() / 2, max(0.0, v) + 0.025, _fmt_num(v, 3), ha="center", va="bottom", fontsize=7.1, fontweight="bold")
        info_lines = [
            f"decay_scale={_fmt_num(ofat_ood.get('decay_scale_on'), 2)} | thr={_fmt_num(ofat_ood.get('threshold'), 2)}",
            f"in-domain max |Δ|={_fmt_num(ofat_ood.get('in_domain_max_abs_diff'), 4)}",
            f"checked: corpus={_fmt(ofat_ood.get('n_in_domain_corpus_checked'), 0)}, test={_fmt(ofat_ood.get('n_in_domain_test_checked'), 0)}",
        ]
        ax_ext.text(
            0.98,
            0.96,
            "\n".join(info_lines),
            transform=ax_ext.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f0fdf4", "edgecolor": "#86efac"},
        )
        ax_ext.set_ylim(0.0, 1.56)
        ax_ext.set_xticks(xe)
        ax_ext.set_xticklabels([_disp_universe(u) for u in u_ext], fontsize=8.3, fontweight="bold")
        ax_ext.set_ylabel("OOD Gate Value", fontsize=9.0, fontweight="bold")
        ax_ext.set_title("(C) OFAT-2: Extreme OOD Gate (OFF vs ON)", fontsize=10.4, fontweight="bold", pad=8)
        ax_ext.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_ext.spines["top"].set_visible(False)
        ax_ext.spines["right"].set_visible(False)
        ax_ext.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", ncol=1)

    # ---- Bottom-Right: Rewired Null OOD Gate Distribution (ON) ----
    u_rw = _ordered_universes(rw_ood)
    if not u_rw:
        _draw_placeholder(ax_rw, "(D) OFAT-2: Rewired Null OOD Gate (ON)", "No rewired_comparison data")
    else:
        rw_deg_on = [_to_float(_as_map(_as_map(rw_ood.get(u)).get("rewired_deg")).get("ood_gate_on_mean"), 0.0) or 0.0 for u in u_rw]
        rw_er_on = [_to_float(_as_map(_as_map(rw_ood.get(u)).get("rewired_er")).get("ood_gate_on_mean"), 0.0) or 0.0 for u in u_rw]
        xr = np.arange(len(u_rw), dtype=np.float64)
        bwr = 0.34
        bd1 = ax_rw.bar(xr - bwr / 2, rw_deg_on, width=bwr, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.55, label="rewired_deg (ON)")
        bd2 = ax_rw.bar(xr + bwr / 2, rw_er_on, width=bwr, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.55, label="rewired_er (ON)")
        top_rw = max(rw_deg_on + rw_er_on, default=0.05)
        ymax_rw = max(0.08, top_rw * 1.42)
        for bar, v in zip(list(bd1) + list(bd2), rw_deg_on + rw_er_on):
            ax_rw.text(bar.get_x() + bar.get_width() / 2, v + ymax_rw * 0.03, _fmt_num(v, 4), ha="center", va="bottom", fontsize=6.6, rotation=0)
        ax_rw.set_ylim(0.0, ymax_rw)
        ax_rw.set_xticks(xr)
        ax_rw.set_xticklabels([_disp_universe(u) for u in u_rw], fontsize=8.3, fontweight="bold")
        ax_rw.set_ylabel("Mean OOD Gate (ON)", fontsize=9.0, fontweight="bold")
        ax_rw.set_title("(D) OFAT-2: Rewired Null Gate Attenuation (OFF baseline = 1.0)", fontsize=10.4, fontweight="bold", pad=8)
        ax_rw.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_rw.spines["top"].set_visible(False)
        ax_rw.spines["right"].set_visible(False)
        ax_rw.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.4, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Reflow Distillation Pareto & Per-Universe Retention
# ---------------------------------------------------------------------------


def plot_reflow_distillation_pareto(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot pure ODE latency vs mean probe Pareto frontier and per-universe retention vs Teacher."""
    out = _ensure_parent(out_path)
    rf = _as_map(summary.get("reflow_distillation"))
    steps_eval = _as_map(rf.get("student_steps_eval"))
    t_lat = _as_map(rf.get("teacher_latency"))
    t_probe = _to_float(rf.get("teacher_five_universe_mean_probe_metric"))
    t_ode_ms = _to_float(t_lat.get("pure_ode_mean_ms"))
    t_nfe = _to_float(t_lat.get("net_forward_nfe"))
    t_steps = _to_float(rf.get("teacher_steps"), _to_float(t_lat.get("steps")))

    fig, (ax_par, ax_ret) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.28)
    title = "Phase U-3: Rectified Flow (Reflow) Distillation Pareto & Per-Universe Retention"

    # Sort student steps numerically
    s_entries: list[tuple[int, str, Mapping[str, Any]]] = []
    for sk, sv in steps_eval.items():
        sd = _as_map(sv)
        st_n = _to_float(sd.get("steps"))
        if st_n is None and str(sk).startswith("step_"):
            st_n = _to_float(str(sk)[5:])
        s_entries.append((int(st_n) if st_n is not None else 999, str(sk), sd))
    s_entries.sort(key=lambda t: t[0])

    # ---- Left Panel: Pure ODE Latency (log x) vs Mean Probe Metric ----
    pts_x: list[float] = []
    pts_y: list[float] = []
    pts_lbl: list[str] = []
    pts_col: list[str] = []
    pts_mk: list[str] = []

    for st_n, sk, sd in s_entries:
        lat = _as_map(sd.get("latency"))
        ode_ms = _to_float(lat.get("pure_ode_mean_ms"))
        pm = _to_float(sd.get("five_universe_mean_probe_metric"))
        if ode_ms is None or ode_ms <= 0.0 or pm is None:
            continue
        nfe = _fmt(lat.get("net_forward_nfe"), 0)
        sp = _fmt_num(sd.get("pure_ode_speedup_ratio"), 2)
        ret = _to_float(sd.get("retention_vs_teacher_mean"))
        ret_s = f"{_fmt_num(ret * 100.0, 1)}%" if ret is not None else "N/A"
        pts_x.append(ode_ms)
        pts_y.append(pm)
        pts_lbl.append(f"{st_n}-step (NFE={nfe})\n{_fmt_num(ode_ms, 2)} ms ({sp}×)\nret={ret_s}")
        pts_col.append(_OI_BLUE)
        pts_mk.append("o")

    has_teacher = t_ode_ms is not None and t_ode_ms > 0.0 and t_probe is not None
    if has_teacher and t_ode_ms is not None and t_probe is not None:
        pts_x.append(t_ode_ms)
        pts_y.append(t_probe)
        t_st_s = _fmt_num(t_steps, 0) if t_steps is not None else "?"
        t_nfe_s = _fmt_num(t_nfe, 0) if t_nfe is not None else "?"
        pts_lbl.append(f"Teacher {t_st_s}-step\n(NFE={t_nfe_s}, CFG)\n{_fmt_num(t_ode_ms, 2)} ms (1.0×)")
        pts_col.append(_OI_VERMILION)
        pts_mk.append("D")

    if not pts_x:
        _draw_placeholder(ax_par, "(A) Pure ODE Latency vs Mean Probe", "No reflow latency/probe data")
    else:
        # Connect student points in ascending step order
        st_only_x = [x for x, m in zip(pts_x, pts_mk) if m == "o"]
        st_only_y = [y for y, m in zip(pts_y, pts_mk) if m == "o"]
        if len(st_only_x) >= 2:
            ax_par.plot(st_only_x, st_only_y, color=_OI_BLUE, linestyle="-", linewidth=1.8, alpha=0.75, zorder=2, label="Reflow Students")
        if has_teacher and t_probe is not None:
            ax_par.axhline(t_probe, color=_OI_VERMILION, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Teacher probe = {_fmt_num(t_probe, 4)}")

        for x_v, y_v, col, mk in zip(pts_x, pts_y, pts_col, pts_mk):
            ax_par.scatter([x_v], [y_v], color=col, marker=mk, s=95 if mk == "D" else 80, edgecolor="#0f172a", linewidth=0.8, zorder=5)

        y_lo = min(pts_y)
        y_hi = max(pts_y)
        y_span = max(y_hi - y_lo, 0.02)
        ax_par.set_ylim(y_lo - y_span * 0.48, y_hi + y_span * 0.58)
        ax_par.set_xscale("log")
        x_lo = min(pts_x)
        x_hi = max(pts_x)
        ax_par.set_xlim(x_lo * 0.50, x_hi * 2.25)

        # Deterministic, non-overlapping label placement using horizontal index
        for idx, (x_v, y_v, lbl, col) in enumerate(zip(pts_x, pts_y, pts_lbl, pts_col)):
            if idx == 0 and len(pts_x) > 1:
                xy_off = (14, 16)
                ha_al = "left"
            elif idx == len(pts_x) - 1 and has_teacher:
                xy_off = (-12, -44)
                ha_al = "right"
            elif idx % 2 == 1:
                xy_off = (0, -48)
                ha_al = "center"
            else:
                xy_off = (0, 18)
                ha_al = "center"
            ax_par.annotate(
                lbl,
                (x_v, y_v),
                textcoords="offset points",
                xytext=xy_off,
                ha=ha_al,
                va="bottom" if xy_off[1] >= 0 else "top",
                fontsize=7.2,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffffff", "edgecolor": col, "alpha": 0.94, "linewidth": 0.8},
            )

        ax_par.set_xlabel("Pure ODE Latency (ms, log scale)", fontsize=9.2, fontweight="bold")
        ax_par.set_ylabel("Mean 0-Grad Probe Metric", fontsize=9.2, fontweight="bold")
        ax_par.set_title("(A) Teacher vs Reflow Student Pareto Frontier", fontsize=10.8, fontweight="bold", pad=10)
        ax_par.grid(True, which="both", linestyle="--", alpha=0.30)
        ax_par.spines["top"].set_visible(False)
        ax_par.spines["right"].set_visible(False)
        ax_par.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # ---- Right Panel: Per-Universe Retention vs Teacher (%) ----
    u_ret = _ordered_universes(*[_as_map(sd.get("per_universe_retention_vs_teacher")) for _, _, sd in s_entries])
    if not u_ret or not s_entries:
        _draw_placeholder(ax_ret, "(B) Per-Universe Retention vs Teacher (%)", "No per_universe_retention_vs_teacher data")
    else:
        xr = np.arange(len(u_ret), dtype=np.float64)
        n_s = len(s_entries)
        bwr = min(0.26, 0.78 / max(1, n_s))
        all_pcts: list[float] = []
        for i, (st_n, _, sd) in enumerate(s_entries):
            rm = _as_map(sd.get("per_universe_retention_vs_teacher"))
            pcts = [(_to_float(rm.get(u), 0.0) or 0.0) * 100.0 for u in u_ret]
            all_pcts.extend(pcts)
            off = (i - (n_s - 1) / 2.0) * bwr
            col = _MODE_COLORS[i % len(_MODE_COLORS)]
            bars = ax_ret.bar(xr + off, pcts, width=bwr, color=col, edgecolor="#0f172a", linewidth=0.5, label=f"{st_n}-step")
            for bar, v in zip(bars, pcts):
                ax_ret.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 2.2,
                    f"{_fmt_num(v, 0)}%",
                    ha="center",
                    va="bottom",
                    fontsize=5.8,
                )
        ax_ret.axhline(100.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Teacher (100%)")
        ax_ret.set_ylim(0.0, max(122.0, max(all_pcts, default=100.0) * 1.16))
        ax_ret.set_xticks(xr)
        ax_ret.set_xticklabels([_disp_universe(u) for u in u_ret], fontsize=8.4, fontweight="bold")
        ax_ret.set_ylabel("Retention vs Teacher (%)", fontsize=9.2, fontweight="bold")
        ax_ret.set_title("(B) Per-Universe Student Retention vs Teacher", fontsize=10.8, fontweight="bold", pad=10)
        ax_ret.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_ret.spines["top"].set_visible(False)
        ax_ret.spines["right"].set_visible(False)
        ax_ret.legend(loc="upper left", ncol=min(4, n_s + 1), fontsize=7.6, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Standalone Base64 HTML Report
# ---------------------------------------------------------------------------


def render_u3_lora_wd_html_report(
    summary: Mapping[str, Any],
    output_html: str | Path,
    image_paths: Mapping[str, str | Path],
) -> Path:
    """Render a standalone single-file HTML report embedding all 4 PNGs as base64."""
    out = _ensure_parent(output_html)
    gate_eval = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(gate_eval.get("gates"))
    details = _as_map(gate_eval.get("details"))
    runtime = _as_map(summary.get("runtime"))
    resume = _as_map(summary.get("resume_telemetry"))
    ast_chk = _as_map(summary.get("ast_self_check"))
    ov = _as_map(summary.get("test_vs_corpus_anchor_overlap"))
    wd = _as_map(summary.get("weight_diffusion"))
    wd_rt = _as_map(wd.get("teacher_checkpoint_roundtrip"))
    rf = _as_map(summary.get("reflow_distillation"))
    rf_rt = _as_map(rf.get("student_checkpoint_roundtrip"))
    corp_pu = _as_map(_as_map(summary.get("corpus_summary")).get("per_universe"))
    test_pu = _as_map(_as_map(summary.get("test_targets_summary")).get("per_universe"))
    ce = _as_map(summary.get("causal_evaluation"))
    ce_pu = _as_map(ce.get("per_universe"))
    ofat_norm = _as_map(summary.get("ofat_normalization"))
    ofat_cfg = _as_map(summary.get("ofat_clamped_cfg"))
    ofat_ood = _as_map(summary.get("ofat_cond_ood_decay"))

    # 1. Gate cards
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

    # 2. Dynamic findings & caveats
    findings = _build_dynamic_findings(summary)
    findings_html = ""
    if findings:
        lis = "".join(f"<li><strong>{html.escape(h)}:</strong> {b}</li>" for h, b in findings)
        findings_html = (
            '<section class="card warn-card">'
            "<h2>Dynamic Findings, Gate Audit &amp; Limitations</h2>"
            f'<ul class="findings">{lis}</ul></section>'
        )

    # 3. Metadata / Audit table
    meta_rows = [
        ("Experiment / Schema", f"{html.escape(str(summary.get('experiment', 'N/A')))} / {html.escape(str(summary.get('schema_version', 'legacy/minimal')))}"),
        ("Overall Gate Status", f"{_status_badge(gate_eval.get('overall_status', 'N/A'))} ({_fmt(gate_eval.get('n_passed'), 0)}/{_fmt(gate_eval.get('n_total'), 0)} passed)"),
        ("Device / AMP / Eval Precision", f"{html.escape(str(runtime.get('device', 'N/A')))} | amp={html.escape(str(runtime.get('amp_dtype', 'N/A')))} | eval_fp32={_fmt(runtime.get('bf16_eval_fp32'))}"),
        ("Elapsed Time / Mode", f"{_fmt_num(summary.get('elapsed_seconds'), 2)} s | mode={html.escape(str(summary.get('mode', 'N/A')))}"),
        ("Backbone Fingerprint (SHA-256)", f"<code>{html.escape(str(summary.get('canonical_backbone_fingerprint_sha256', 'N/A'))[:24])}...</code>"),
        ("Trainable Params / Layer Groups", f"{_fmt(summary.get('trainable_param_count'), 0)} | groups={_fmt(summary.get('n_layer_groups'), 0)} | cond_dim={_fmt(wd.get('conditioner_feature_dim'), 0)}"),
        ("Resume Telemetry", f"enabled={_fmt(resume.get('resume_enabled'))} | corpus trained/resumed={_fmt(resume.get('trained_corpus_count'), 0)}/{_fmt(resume.get('resumed_corpus_count'), 0)} | test trained/resumed={_fmt(resume.get('trained_test_count'), 0)}/{_fmt(resume.get('resumed_test_count'), 0)}"),
        ("Anchor Overlap (test vs corpus)", f"mean={_fmt_num(ov.get('overall_mean_overlap_ratio'), 4)} | max={_fmt_num(ov.get('overall_max_overlap_ratio'), 4)}"),
        ("AST Self-Check", f"pass={_fmt(ast_chk.get('pass'))} | inv1_pass={_fmt(ast_chk.get('inv1_pass'))} | bare_assert={_fmt(ast_chk.get('bare_assert_count'), 0)} | script_bare_assert={_fmt(ast_chk.get('script_bare_assert_count'), 0)}"),
        ("Teacher v3 safetensors Roundtrip", f"exact={_fmt(wd_rt.get('exact_roundtrip'))} | max_abs_diff={_fmt_num(wd_rt.get('max_abs_diff'), 6)} | format={html.escape(str(wd_rt.get('format', 'N/A')))}"),
        ("Student v3 safetensors Roundtrip", f"exact={_fmt(rf_rt.get('exact_roundtrip'))} | max_abs_diff={_fmt_num(rf_rt.get('max_abs_diff'), 6)} | format={html.escape(str(rf_rt.get('format', 'N/A')))}"),
    ]
    meta_rows_html = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in meta_rows)

    # 4. Corpus & Test targets table
    u_all = _ordered_universes(corp_pu, test_pu, ce_pu)
    corp_rows_html: list[str] = []
    for u in u_all:
        cd = _as_map(corp_pu.get(u))
        td = _as_map(test_pu.get(u))
        cp, cps, cpr, cprs = _extract_primary_probe(cd)
        tp, tps, tpr, tprs = _extract_primary_probe(td)
        f5 = _fmt_num(cd.get("mean_f_top5"), 4) if cd.get("mean_f_top5") is not None else "—"
        corp_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(u)}</code></td>"
            f"<td>{_fmt_pm(cp, cps, 4)}</td>"
            f"<td>{_fmt_pm(cpr, cprs, 4)}</td>"
            f"<td>{_fmt_pm(cd.get('mean_final_lora_l2'), cd.get('std_final_lora_l2'), 2)}</td>"
            f"<td>{_fmt_num(cd.get('mean_effective_rank'), 2)}</td>"
            f"<td>{f5}</td>"
            f"<td>{_fmt_pm(tp, tps, 4)}</td>"
            f"<td>{_fmt_pm(tpr, tprs, 4)}</td>"
            "</tr>"
        )

    # 5. Causal Evaluation table
    causal_rows_html: list[str] = []
    for u in _ordered_universes(ce_pu):
        ud = _as_map(ce_pu.get(u))
        conds = _as_map(ud.get("conditions"))
        m = _as_map(conds.get("matched"))
        r_i = _as_map(conds.get("random_init"))
        sw = _as_map(conds.get("swapped"))
        rwd = _as_map(conds.get("rewired_deg"))
        rwe = _as_map(conds.get("rewired_er"))
        orc = _as_map(conds.get("supervised_oracle"))
        wins = _as_map(ud.get("causal_wins"))
        w_ok = sum(1 for v in wins.values() if bool(v))
        causal_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(u)}</code></td>"
            f"<td>{_fmt_pm(_as_map(m.get('probe_metric')).get('mean'), _as_map(m.get('probe_metric')).get('std'), 4)}</td>"
            f"<td>{_fmt_pm(_as_map(m.get('direct_metric')).get('mean'), _as_map(m.get('direct_metric')).get('std'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(r_i.get('probe_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(sw.get('probe_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(rwd.get('probe_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(rwe.get('probe_metric')).get('mean'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(orc.get('probe_metric')).get('mean'), 4)}</td>"
            f"<td>{w_ok}/{len(wins) if wins else 0}</td>"
            "</tr>"
        )

    # 6. OFAT-1 Normalization table
    norm_modes = _as_map(ofat_norm.get("modes"))
    norm_rows_html: list[str] = []
    for mk in sorted(norm_modes.keys()):
        md = _as_map(norm_modes.get(mk))
        norm_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(mk))}</code></td>"
            f"<td>{_fmt_num(md.get('direction_l2_ratio'), 4)}</td>"
            f"<td>{_fmt_num(md.get('min_retention_ratio'), 4)}</td>"
            f"<td>{_fmt_num(md.get('explained_variance_ratio'), 4)}</td>"
            f"<td>{_fmt_num(md.get('five_universe_mean_matched_probe'), 4)}</td>"
            f"<td>{_fmt(md.get('total_latent_dim'), 0)}</td>"
            "</tr>"
        )

    # 7. Reflow table
    rf_rows_html: list[str] = []
    t_lat = _as_map(rf.get("teacher_latency"))
    if t_lat:
        rf_rows_html.append(
            "<tr>"
            f"<td>Teacher ({_fmt(rf.get('teacher_steps'), 0)}-step, CFG)</td>"
            f"<td>{_fmt(t_lat.get('net_forward_nfe'), 0)}</td>"
            f"<td>{_fmt_num(t_lat.get('pure_ode_mean_ms'), 2)}</td>"
            f"<td>1.00×</td>"
            f"<td>{_fmt_num(rf.get('teacher_five_universe_mean_probe_metric'), 4)}</td>"
            f"<td>100.00%</td>"
            "</tr>"
        )
    s_eval = _as_map(rf.get("student_steps_eval"))
    for sk in sorted(s_eval.keys(), key=lambda k: _to_float(_as_map(s_eval.get(k)).get("steps"), 999) or 999):
        sd = _as_map(s_eval.get(sk))
        sl = _as_map(sd.get("latency"))
        ret = _to_float(sd.get("retention_vs_teacher_mean"))
        ret_s = f"{_fmt_num(ret * 100.0, 2)}%" if ret is not None else "N/A"
        rf_rows_html.append(
            "<tr>"
            f"<td>Student ({_fmt(sd.get('steps'), 0)}-step)</td>"
            f"<td>{_fmt(sl.get('net_forward_nfe'), 0)}</td>"
            f"<td>{_fmt_num(sl.get('pure_ode_mean_ms'), 2)}</td>"
            f"<td>{_fmt_num(sd.get('pure_ode_speedup_ratio'), 2)}×</td>"
            f"<td>{_fmt_num(sd.get('five_universe_mean_probe_metric'), 4)}</td>"
            f"<td>{ret_s}</td>"
            "</tr>"
        )

    # 8. Embed 4 PNG figures
    fig_specs = [
        ("fig1_corpus_and_normalization_ofat", "Figure 1 — Corpus Quality, Raw LoRA L2 Balance & Normalization OFAT"),
        ("fig2_five_world_causal_and_direct_gap", "Figure 2 — 6-Condition 0-Grad Causal Evaluation & Probe vs Direct Gap"),
        ("fig3_cfg_ood_ofat_diagnostics", "Figure 3 — OFAT-3 Clamped CFG & OFAT-2 cond_ood_decay_scale Diagnostics"),
        ("fig4_reflow_distillation_pareto", "Figure 4 — Reflow Distillation Pareto Frontier & Per-Universe Retention"),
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
    cfg_modes_txt = html.escape(", ".join(str(m) for m in _as_list(ofat_cfg.get("clip_modes"))) or "N/A")
    ood_diff_txt = _fmt_num(ofat_ood.get("in_domain_max_abs_diff"), 4)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — Phase U-3 (Fixed-Basis LoRA 5-World Weight Diffusion) Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; line-height: 1.48; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 24px; }}
  header {{ background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; color: #f8fafc; padding: 22px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #94a3b8; font-size: 13px; }}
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
  .muted {{ color: #94a3b8; font-size: 12px; margin: 0 0 8px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — Phase U-3: 5-World Fixed-Basis LoRA Weight Diffusion Report</h1>
    <div class="meta">Schema: {schema_ver} | Created: {created_at} | Device: {device_s} ({amp_s}) | Elapsed: {elapsed} s | CFG Modes: {cfg_modes_txt} | OOD In-Domain max |Δ|: {ood_diff_txt}</div>
  </header>

  <section class="card">
    <h2>Gate Summary</h2>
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
      <h2>OFAT-1 Normalization Mode Comparison</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Mode</th><th>Dir L2 Ratio</th><th>Min Ret</th><th>Exp Var</th><th>Mean Match Probe</th><th>Latent Dim</th></tr></thead>
        <tbody>{"".join(norm_rows_html) or '<tr><td colspan="6">Normalization OFAT entries unavailable.</td></tr>'}</tbody>
      </table></div>
      <h2 style="margin-top:16px;">Reflow Distillation Summary</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th><th>NFE</th><th>Pure ODE (ms)</th><th>Speedup</th><th>Mean Probe</th><th>Retention</th></tr></thead>
        <tbody>{"".join(rf_rows_html) or '<tr><td colspan="6">Reflow distillation entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>
  </div>

  <section class="card">
    <h2>Corpus &amp; Held-Out Test Target Summary</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Corpus Primary</th><th>Corpus Probe</th><th>Corpus LoRA L2</th><th>Eff Rank</th><th>F_top5</th><th>Test Primary</th><th>Test Probe</th></tr></thead>
      <tbody>{"".join(corp_rows_html) or '<tr><td colspan="8">Corpus/test target entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>0-Grad Causal Evaluation (Matched vs Controls &amp; Direct Head)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Universe</th><th>Match Probe</th><th>Match Direct</th><th>Rand</th><th>Swap</th><th>RwDeg</th><th>RwER</th><th>Oracle</th><th>Wins</th></tr></thead>
      <tbody>{"".join(causal_rows_html) or '<tr><td colspan="9">Causal evaluation entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>
</div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Unified Orchestrator & Read-Only CLI
# ---------------------------------------------------------------------------


def _guard_artifacts_output(output_dir: Path, *, allow_artifacts_output: bool) -> None:
    """Reject accidental writes under ``artifacts/`` unless explicitly opted in."""
    if allow_artifacts_output:
        return
    resolved = output_dir.resolve()
    parts_lower = [p.lower() for p in resolved.parts]
    if "artifacts" in parts_lower:
        raise ValueError(
            f"Refusing to write to artifacts/ path without --allow-artifacts-output: {output_dir}"
        )


def render_all_u3_lora_wd_artifacts(
    summary_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Read ``summary_path`` (read-only) and emit all 4 PNGs plus ``report.html`` into ``output_dir``."""
    s_path = Path(summary_path)
    if not s_path.is_file():
        raise FileNotFoundError(f"summary.json not found: {s_path}")
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError(f"summary.json root must be a JSON object, got {type(summary).__name__}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths: dict[str, Path] = {
        "fig1_corpus_and_normalization_ofat": plot_corpus_and_normalization_ofat(
            summary, out_dir / "fig1_corpus_and_normalization_ofat.png"
        ),
        "fig2_five_world_causal_and_direct_gap": plot_five_world_causal_and_direct_gap(
            summary, out_dir / "fig2_five_world_causal_and_direct_gap.png"
        ),
        "fig3_cfg_ood_ofat_diagnostics": plot_cfg_and_ood_ofat_diagnostics(
            summary, out_dir / "fig3_cfg_ood_ofat_diagnostics.png"
        ),
        "fig4_reflow_distillation_pareto": plot_reflow_distillation_pareto(
            summary, out_dir / "fig4_reflow_distillation_pareto.png"
        ),
    }
    report_path = render_u3_lora_wd_html_report(summary, out_dir / "report.html", image_paths)
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp12_u3_5world_wd summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        required=True,
        help="Path to existing summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write 4 PNGs and report.html.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (this CLI never modifies summary.json or checkpoints).",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing outputs under an artifacts/ directory.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only Phase U-3 visualization rendering."""
    args = _parse_cli_args(argv)
    _guard_artifacts_output(args.output_dir, allow_artifacts_output=bool(args.allow_artifacts_output))
    rendered = render_all_u3_lora_wd_artifacts(args.summary_path, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
