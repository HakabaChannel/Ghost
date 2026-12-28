"""Phase G-0 / G-0.5: Direct-on-Ghost Execution & Frozen Substrate Viewer (P-6 compliant).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both Phase G-0.5 summaries (with ``g05_audits`` / OFAT blocks) and
minimal/legacy Phase G-0 summaries gracefully (R-7).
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
import numpy as np

from ghost.viz._common import (
    _encode_png_base64,
    _ensure_parent,
    _fmt,
    _fmt_num,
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


def _to_raw_float(val: Any, default: float | None = None) -> float | None:
    """Parse finite float without snapping tiny positive values (e.g. 1e-14) to zero."""
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _ordered_universes(summary: Mapping[str, Any]) -> list[str]:
    worlds = _as_map(summary.get("worlds"))
    declared = [str(u) for u in _as_list(summary.get("universe_order")) if str(u) in worlds]
    remaining = [str(u) for u in _DEFAULT_UNIVERSE_ORDER if u in worlds and u not in declared]
    extras = sorted(str(u) for u in worlds.keys() if str(u) not in declared and str(u) not in remaining)
    return declared + remaining + extras


def _split_families(summary: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    worlds = _as_map(summary.get("worlds"))
    cont: list[str] = []
    disc: list[str] = []
    for u in _ordered_universes(summary):
        fam = str(_as_map(worlds.get(u)).get("family", ""))
        if fam == "discrete_algorithmic" or (not fam and u in ("modular", "dyck")):
            disc.append(u)
        else:
            cont.append(u)
    return cont, disc


def _disp_universe(name: str) -> str:
    pretty = {
        "pendulum": "Pendulum",
        "lorenz": "Lorenz",
        "maze": "Maze",
        "modular": "Modular Z_59",
        "dyck": "Dyck-2",
    }
    return pretty.get(name, name.replace("_", " ").title())


def _gate_status(entry: Any) -> str:
    if isinstance(entry, Mapping):
        return str(entry.get("status", "N/A")).upper()
    if entry is None:
        return "N/A"
    return str(entry).upper()


def _status_color(status: str) -> str:
    s = status.upper()
    if s == "PASS":
        return _OI_GREEN
    if s == "PARTIAL":
        return _OI_ORANGE
    if s == "FAIL" or s == "PIVOT":
        return _OI_VERMILION
    return _OI_SLATE


def _status_badge(status: Any) -> str:
    s = _gate_status(status)
    esc = html.escape(s)
    cls = "na"
    if s == "PASS":
        cls = "pass"
    elif s == "PARTIAL":
        cls = "partial"
    elif s in ("FAIL", "PIVOT"):
        cls = "fail"
    return f'<span class="badge {cls}">{esc}</span>'


def _load_summary(path: str | Path) -> dict[str, Any]:
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {in_path}")
    text = in_path.read_text(encoding="utf-8")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {in_path}, got {type(parsed).__name__}.")
    return parsed


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)


# ---------------------------------------------------------------------------
# Figure 1: Mode 1 Pure 0-Backprop Causal Breakthrough
# ---------------------------------------------------------------------------


def render_fig1_mode1(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render Mode 1 (0-backprop) continuous R^2 & discrete non-commutative accuracy."""
    _ensure_parent(out_path)
    worlds = _as_map(summary.get("worlds"))
    cont_u, disc_u = _split_families(summary)

    fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Left panel: Continuous / Graph Mode 1 (R^2)
    if cont_u:
        cond_specs_c = [
            ("matched_sheaf_hopfield", "Matched Ghost", _OI_BLUE),
            ("raw_input_kernel", "Raw Kernel", _OI_SLATE),
            ("scalar_diffusion", "Scalar Diff", _OI_SKY),
            ("rewired_deg", "Rewired Deg", _OI_ORANGE),
            ("rewired_er", "Rewired ER", _OI_VERMILION),
            ("swapped", "Swapped", _OI_PURPLE),
        ]
        x = np.arange(len(cont_u), dtype=np.float64)
        width = 0.125
        offsets = (np.arange(len(cond_specs_c)) - (len(cond_specs_c) - 1) / 2.0) * width
        ymin, ymax = 0.0, 1.0
        for idx, (ckey, clabel, col) in enumerate(cond_specs_c):
            vals = []
            for u in cont_u:
                m1c = _as_map(_as_map(_as_map(worlds.get(u)).get("mode1")).get("conditions"))
                v = _to_float(_as_map(m1c.get(ckey)).get("direct_metric"), 0.0)
                vals.append(0.0 if v is None else v)
            ymin = min(ymin, min(vals) - 0.12)
            ymax = max(ymax, max(vals) + 0.16)
            bars = ax_c.bar(x + offsets[idx], vals, width=width * 0.92, label=clabel, color=col, zorder=3)
            if ckey == "matched_sheaf_hopfield":
                for b_idx, bar in enumerate(bars):
                    v = vals[b_idx]
                    u = cont_u[b_idx]
                    d_raw = _to_float(_as_map(_as_map(worlds.get(u)).get("mode1")).get("delta_vs_raw_input_kernel"))
                    lbl = f"{_fmt_num(v, 2)}"
                    if d_raw is not None:
                        lbl += f"\n(d={_fmt_num(d_raw, 2, signed=True)})"
                    ax_c.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        max(v, 0.0) + 0.03,
                        lbl,
                        ha="center",
                        va="bottom",
                        fontsize=8.0,
                        fontweight="bold",
                        color=_OI_DARK,
                    )
        ax_c.axhline(0.0, color=_OI_DARK, linewidth=0.9, zorder=2)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels([_disp_universe(u) for u in cont_u], fontsize=10)
        ax_c.set_ylim(max(ymin, -1.15), min(max(ymax, 1.05), 1.32))
        ax_c.set_ylabel("Mode 1 Direct R^2 (0-Backprop)", fontsize=10)
        ax_c.set_title("A. Continuous & Graph Mode 1 (Trap-1 & Causal Controls)", fontsize=11, fontweight="bold")
        ax_c.legend(loc="lower left", fontsize=8.0, ncol=2, frameon=True, framealpha=0.9)
        _style_axis(ax_c)
    else:
        ax_c.text(0.5, 0.5, "No continuous worlds in summary", ha="center", va="center", color=_OI_SLATE)
        ax_c.set_axis_off()

    # Right panel: Discrete Algorithmic Mode 1 (Accuracy / Exact Match)
    if disc_u:
        cond_specs_d = [
            ("matched_action_householder", "Action Householder", _OI_BLUE),
            ("scalar_diffusion", "Scalar Diffusion", _OI_VERMILION),
            ("raw_input_kernel", "Raw Kernel", _OI_SLATE),
            ("rewired_deg", "Rewired Deg", _OI_ORANGE),
            ("rewired_er", "Rewired ER", _OI_SKY),
            ("swapped", "Swapped", _OI_PURPLE),
        ]
        x = np.arange(len(disc_u), dtype=np.float64)
        width = 0.125
        offsets = (np.arange(len(cond_specs_d)) - (len(cond_specs_d) - 1) / 2.0) * width
        for idx, (ckey, clabel, col) in enumerate(cond_specs_d):
            vals = []
            for u in disc_u:
                m1c = _as_map(_as_map(_as_map(worlds.get(u)).get("mode1")).get("conditions"))
                v = _to_float(_as_map(m1c.get(ckey)).get("direct_metric"), 0.0)
                vals.append(0.0 if v is None else v)
            bars = ax_d.bar(x + offsets[idx], vals, width=width * 0.92, label=clabel, color=col, zorder=3)
            if ckey in ("matched_action_householder", "scalar_diffusion"):
                for b_idx, bar in enumerate(bars):
                    v = vals[b_idx]
                    ax_d.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.025,
                        _fmt_num(v, 3),
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold" if ckey == "matched_action_householder" else "normal",
                        color=_OI_DARK if ckey == "matched_action_householder" else _OI_VERMILION,
                    )
        # Annotate commutator norm per discrete world above each world's bar cluster (clear of legend).
        for b_idx, u in enumerate(disc_u):
            comm = _to_raw_float(_as_map(worlds.get(u)).get("commutator_norm"))
            if comm is not None:
                c_tag = f"||[Qa,Qb]||_F = {comm:.2e}" if comm < 1e-2 else f"||[Qa,Qb]||_F = {comm:.2f}"
                m1c_u = _as_map(_as_map(_as_map(worlds.get(u)).get("mode1")).get("conditions"))
                top_bar = float(
                    _to_float(_as_map(m1c_u.get("matched_action_householder")).get("direct_metric"), 0.8)
                    or 0.8
                )
                ax_d.text(
                    x[b_idx],
                    top_bar + 0.11,
                    c_tag,
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
                )
        ax_d.axhline(0.60, color=_OI_GREEN, linestyle=":", linewidth=1.2, label="G0-3 Threshold (0.60)", zorder=2)
        ax_d.set_xticks(x)
        ax_d.set_xticklabels([_disp_universe(u) for u in disc_u], fontsize=10)
        ax_d.set_ylim(0.0, 1.42)
        ax_d.set_ylabel("Mode 1 Direct Acc / Exact Match (0-Backprop)", fontsize=10)
        ax_d.set_title("B. Discrete Non-Commutative Mode 1 (Trap-3 Breakthrough)", fontsize=11, fontweight="bold")
        ax_d.legend(loc="upper center", fontsize=7.8, ncol=3, frameon=True, framealpha=0.94)
        _style_axis(ax_d)
    else:
        ax_d.text(0.5, 0.5, "No discrete worlds in summary", ha="center", va="center", color=_OI_SLATE)
        ax_d.set_axis_off()

    rev = html.unescape(str(summary.get("phase_revision", "G-0")))
    fig.suptitle(f"Phase {rev} Mode 1: Pure 0-Backprop Direct-on-Ghost Execution", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Mode 2 Frozen Substrate Causal Dominance + G-0.5 OFAT Audits
# ---------------------------------------------------------------------------


def render_fig2_mode2_and_ofat(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render Mode 2 causal dominance across all 5 worlds and G-0.5 OFAT ablations."""
    _ensure_parent(out_path)
    worlds = _as_map(summary.get("worlds"))
    universes = _ordered_universes(summary)
    cont_u, disc_u = _split_families(summary)
    audits = _as_map(summary.get("g05_audits"))

    fig = plt.figure(figsize=(14.4, 5.8), dpi=160)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.45, 1.0), height_ratios=(1.0, 1.0), hspace=0.45, wspace=0.28)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_ofat_c = fig.add_subplot(gs[0, 1])
    ax_ofat_d = fig.add_subplot(gs[1, 1])

    # Left: Mode 2 all 5 worlds
    if universes:
        cond_specs = [
            ("matched_frozen_substrate", "Matched Frozen Ghost", _OI_BLUE),
            ("vanilla_transformer", "Vanilla Transformer", _OI_GREEN),
            ("rewired_deg_substrate", "Rewired Deg", _OI_ORANGE),
            ("rewired_er_substrate", "Rewired ER", _OI_VERMILION),
            ("swapped_substrate", "Swapped", _OI_PURPLE),
            ("random_init", "Random Init", _OI_SLATE),
        ]
        x = np.arange(len(universes), dtype=np.float64)
        width = 0.13
        offsets = (np.arange(len(cond_specs)) - (len(cond_specs) - 1) / 2.0) * width
        ymin, ymax = -0.08, 1.05
        for idx, (ckey, clabel, col) in enumerate(cond_specs):
            vals = []
            for u in universes:
                m2c = _as_map(_as_map(_as_map(worlds.get(u)).get("mode2")).get("conditions"))
                v = _to_float(_as_map(m2c.get(ckey)).get("direct_metric"), 0.0)
                vals.append(0.0 if v is None else v)
            ymin = min(ymin, min(vals) - 0.06)
            ymax = max(ymax, max(vals) + 0.14)
            bars = ax_main.bar(x + offsets[idx], vals, width=width * 0.92, label=clabel, color=col, zorder=3)
            if ckey == "matched_frozen_substrate":
                for b_idx, bar in enumerate(bars):
                    v = vals[b_idx]
                    wins = int(_as_map(_as_map(worlds.get(universes[b_idx])).get("mode2")).get("n_causal_wins", 0))
                    ax_main.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        max(v, 0.0) + 0.025,
                        f"{_fmt_num(v, 2)}\n({wins}/3)",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold",
                        color=_OI_DARK,
                    )
        ax_main.axhline(0.0, color=_OI_DARK, linewidth=0.9, zorder=2)
        ax_main.set_xticks(x)
        ax_main.set_xticklabels([_disp_universe(u) for u in universes], fontsize=9.5)
        ax_main.set_ylim(max(ymin, -0.25), min(max(ymax, 1.08), 1.18))
        ax_main.set_ylabel("Mode 2 Direct Metric (R^2 or Acc/Exact)", fontsize=10)
        ax_main.set_title("A. Mode 2 Frozen-Ghost Trunk Replacement (All Universes)", fontsize=11, fontweight="bold")
        ax_main.legend(loc="upper right", fontsize=8.0, ncol=2, frameon=True, framealpha=0.92)
        _style_axis(ax_main)
    else:
        ax_main.text(0.5, 0.5, "No worlds available", ha="center", va="center", color=_OI_SLATE)
        ax_main.set_axis_off()

    # Top-right: OFAT-1 Continuous MLP vs Geometric Causal Margin
    ofat_c_map = _as_map(audits.get("ofat_continuous_mlp_vs_geometric"))
    if ofat_c_map and cont_u:
        xc = np.arange(len(cont_u), dtype=np.float64)
        mlp_m = [float(_to_float(_as_map(ofat_c_map.get(u)).get("mlp_causal_margin_vs_deg"), 0.0) or 0.0) for u in cont_u]
        geo_m = [float(_to_float(_as_map(ofat_c_map.get(u)).get("geometric_causal_margin_vs_deg"), 0.0) or 0.0) for u in cont_u]
        w = 0.34
        b1 = ax_ofat_c.bar(xc - w / 2.0, mlp_m, width=w, label="Legacy MLP Boundary", color=_OI_SLATE, zorder=3)
        b2 = ax_ofat_c.bar(xc + w / 2.0, geo_m, width=w, label="Geometric Boundary (G-0.5)", color=_OI_BLUE, zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                v = float(bar.get_height())
                ax_ofat_c.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(v, 0.0) + 0.005,
                    _fmt_num(v, 3, signed=True),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
        top_c = max(max(mlp_m + geo_m, default=0.1) * 1.32, 0.08)
        bot_c = min(min(mlp_m + geo_m, default=0.0) - 0.03, 0.0)
        ax_ofat_c.axhline(0.0, color=_OI_DARK, linewidth=0.8)
        ax_ofat_c.set_xticks(xc)
        ax_ofat_c.set_xticklabels([_disp_universe(u) for u in cont_u], fontsize=9)
        ax_ofat_c.set_ylim(bot_c, top_c)
        ax_ofat_c.set_ylabel("Causal Margin\n(Matched - RwDeg)", fontsize=8.5)
        ax_ofat_c.set_title("B. OFAT-1: Bypass Suppression (MLP vs Geometric)", fontsize=10, fontweight="bold")
        ax_ofat_c.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)
        _style_axis(ax_ofat_c)
    else:
        ax_ofat_c.text(0.5, 0.5, "Legacy summary (no OFAT-1 MLP vs Geometric)", ha="center", va="center", color=_OI_SLATE, fontsize=9)
        ax_ofat_c.set_axis_off()

    # Bottom-right: OFAT-2 Discrete Linear vs Hopfield Readout
    ofat_d_map = _as_map(audits.get("ofat_discrete_hopfield_vs_linear"))
    if ofat_d_map and disc_u:
        xd = np.arange(len(disc_u), dtype=np.float64)
        lin_v = [float(_to_float(_as_map(ofat_d_map.get(u)).get("linear_readout_direct_metric"), 0.0) or 0.0) for u in disc_u]
        hop_v = [float(_to_float(_as_map(ofat_d_map.get(u)).get("hopfield_readout_direct_metric"), 0.0) or 0.0) for u in disc_u]
        w = 0.34
        b1 = ax_ofat_d.bar(xd - w / 2.0, lin_v, width=w, label="Linear Readout", color=_OI_SLATE, zorder=3)
        b2 = ax_ofat_d.bar(xd + w / 2.0, hop_v, width=w, label="Frozen Hopfield Readout", color=_OI_GREEN, zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                v = float(bar.get_height())
                ax_ofat_d.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.025,
                    _fmt_num(v, 3),
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
        ax_ofat_d.set_xticks(xd)
        ax_ofat_d.set_xticklabels([_disp_universe(u) for u in disc_u], fontsize=9)
        ax_ofat_d.set_ylim(0.0, min(max(max(lin_v + hop_v, default=0.5) + 0.22, 0.9), 1.15))
        ax_ofat_d.set_ylabel("Mode 2 Direct\nAcc / Exact", fontsize=8.5)
        ax_ofat_d.set_title("C. OFAT-2: Discrete Hopfield Associative Readout", fontsize=10, fontweight="bold")
        ax_ofat_d.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.9)
        _style_axis(ax_ofat_d)
    else:
        ax_ofat_d.text(0.5, 0.5, "Legacy summary (no OFAT-2 Hopfield Readout)", ha="center", va="center", color=_OI_SLATE, fontsize=9)
        ax_ofat_d.set_axis_off()

    rev = str(summary.get("phase_revision", "G-0"))
    fig.suptitle(f"Phase {rev} Mode 2: Frozen Substrate Dominance & G-0.5 OFAT Audits", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.10)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Hardware-Lottery CPU Latency & Boundary Parameter Efficiency
# ---------------------------------------------------------------------------


def render_fig3_latency_and_params(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render CPU latency ratio vs Transformer (<= 2.0x gate) and boundary parameter ratios."""
    _ensure_parent(out_path)
    worlds = _as_map(summary.get("worlds"))
    universes = _ordered_universes(summary)
    gates = _as_map(_as_map(summary.get("gate_evaluation")).get("gates"))
    g4 = _as_map(gates.get("G0-4"))
    lat_thresh = float(_to_float(g4.get("threshold_max_latency_ratio"), 2.0) or 2.0)

    fig, (ax_l, ax_p) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=160)
    fig.patch.set_facecolor("white")

    if universes:
        y = np.arange(len(universes), dtype=np.float64)
        ratios = []
        ghost_ms = []
        tf_ms = []
        param_pcts = []
        b_counts = []
        tf_counts = []
        for u in universes:
            m2 = _as_map(_as_map(worlds.get(u)).get("mode2"))
            lat = _as_map(m2.get("latency_telemetry"))
            r = float(_to_float(lat.get("latency_ratio_vs_transformer"), 0.0) or 0.0)
            gm = float(_to_float(lat.get("ghost_substrate_ms_per_batch"), 0.0) or 0.0)
            tm = float(_to_float(lat.get("vanilla_transformer_ms_per_batch"), 0.0) or 0.0)
            ratios.append(r)
            ghost_ms.append(gm)
            tf_ms.append(tm)

            m2c = _as_map(m2.get("conditions"))
            bp = float(_to_float(_as_map(_as_map(m2c.get("matched_frozen_substrate")).get("param_counts")).get("trainable_boundary_params"), 0.0) or 0.0)
            tp = float(_to_float(_as_map(_as_map(m2c.get("vanilla_transformer")).get("param_counts")).get("total_trainable_params"), 1.0) or 1.0)
            b_counts.append(int(bp))
            tf_counts.append(int(tp))
            param_pcts.append(100.0 * bp / max(tp, 1.0))

        # Left: Latency ratio horizontal bar chart
        bar_cols = [_OI_GREEN if r <= lat_thresh else _OI_VERMILION for r in ratios]
        bars_l = ax_l.barh(y, ratios, color=bar_cols, height=0.58, zorder=3)
        ax_l.axvline(lat_thresh, color=_OI_VERMILION, linestyle="--", linewidth=1.6, label=f"G0-4 Limit ({_fmt_num(lat_thresh, 1)}x)", zorder=4)
        ax_l.axvline(1.0, color=_OI_SLATE, linestyle=":", linewidth=1.2, label="1.0x Parity vs TF", zorder=2)
        xmax_l = max(max(ratios, default=2.0) * 1.56, lat_thresh * 1.48)
        for idx, bar in enumerate(bars_l):
            r = ratios[idx]
            ax_l.text(
                r + xmax_l * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{_fmt_num(r, 2)}x  ({_fmt_num(ghost_ms[idx], 2)}/{_fmt_num(tf_ms[idx], 2)} ms)",
                va="center",
                ha="left",
                fontsize=8.4,
                fontweight="bold" if r <= lat_thresh else "normal",
                color=_OI_DARK,
            )
        ax_l.set_yticks(y)
        ax_l.set_yticklabels([_disp_universe(u) for u in universes], fontsize=9.5)
        ax_l.invert_yaxis()
        ax_l.set_xlim(0.0, xmax_l)
        ax_l.set_xlabel("Batched Inference Latency Ratio (Ghost / Vanilla Transformer)", fontsize=9.5)
        ax_l.set_title("A. Hardware-Lottery CPU Latency Gate (G0-4)", fontsize=11, fontweight="bold")
        ax_l.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

        # Right: Trainable boundary parameter ratio (%)
        bars_p = ax_p.barh(y, param_pcts, color=_OI_BLUE, height=0.58, zorder=3)
        ax_p.axvline(100.0, color=_OI_SLATE, linestyle="--", linewidth=1.3, label="100% (Vanilla TF Params)", zorder=2)
        xmax_p = max(max(param_pcts, default=100.0) * 1.58, 148.0)
        for idx, bar in enumerate(bars_p):
            pct = param_pcts[idx]
            ax_p.text(
                pct + xmax_p * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{_fmt_num(pct, 1)}%  ({b_counts[idx]:,} / {tf_counts[idx]:,})",
                va="center",
                ha="left",
                fontsize=8.4,
                color=_OI_DARK,
            )
        ax_p.set_yticks(y)
        ax_p.set_yticklabels([_disp_universe(u) for u in universes], fontsize=9.5)
        ax_p.invert_yaxis()
        ax_p.set_xlim(0.0, xmax_p)
        ax_p.set_xlabel("Trainable Boundary Params / Vanilla TF Params (%)", fontsize=9.5)
        ax_p.set_title("B. Thin Boundary Parameter Efficiency", fontsize=11, fontweight="bold")
        ax_p.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    else:
        ax_l.set_axis_off()
        ax_p.set_axis_off()

    rev = str(summary.get("phase_revision", "G-0"))
    fig.suptitle(f"Phase {rev} Efficiency: Batched CPU Latency & Thin Boundary Footprint", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Mechanical Gate Scorecard & Representation Health (P-4)
# ---------------------------------------------------------------------------


def render_fig4_gates_and_health(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render mechanical gate summary scorecard and representation effective rank telemetry."""
    _ensure_parent(out_path)
    worlds = _as_map(summary.get("worlds"))
    universes = _ordered_universes(summary)
    ge = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(ge.get("gates"))

    fig, (ax_g, ax_h) = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
    fig.patch.set_facecolor("white")

    # Left: Gate scorecard table-like visual
    ax_g.set_xlim(0.0, 1.0)
    ax_g.set_ylim(0.0, 1.0)
    ax_g.axis("off")
    verdict = str(ge.get("overall_verdict", "N/A")).upper()
    n_pass = ge.get("n_gates_passed", "?")
    n_tot = ge.get("n_gates_total", "?")
    ax_g.set_title(
        f"A. Pre-Registered Gates — Verdict: {verdict} ({n_pass}/{n_tot})",
        fontsize=11,
        fontweight="bold",
        color=_status_color(verdict),
    )

    gate_ids = [gid for gid in ("G0-1", "G0-2", "G0-3", "G0-4") if gid in gates]
    if not gate_ids:
        gate_ids = list(gates.keys())

    if gate_ids:
        step_y = 0.88 / max(len(gate_ids), 1)
        for idx, gid in enumerate(gate_ids):
            gd = _as_map(gates.get(gid))
            st = _gate_status(gd)
            col = _status_color(st)
            y_top = 0.93 - idx * step_y
            y_bot = y_top - step_y * 0.80
            rect = plt.Rectangle((0.02, y_bot), 0.96, y_top - y_bot, facecolor="#f8fafc", edgecolor=col, linewidth=1.8)
            ax_g.add_patch(rect)
            badge = plt.Rectangle((0.035, y_bot + 0.025), 0.14, (y_top - y_bot) - 0.05, facecolor=col, edgecolor="none")
            ax_g.add_patch(badge)
            y_mid = 0.5 * (y_top + y_bot)
            ax_g.text(0.105, y_mid, f"{gid}\n{st}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            name = str(gd.get("name", gid))
            detail = _summarize_gate_detail(gid, gd)
            ax_g.text(0.195, y_mid + 0.032, name, ha="left", va="center", color=_OI_DARK, fontsize=8.0, fontweight="bold")
            ax_g.text(0.195, y_mid - 0.036, detail, ha="left", va="center", color=_OI_SLATE, fontsize=7.8)
    else:
        ax_g.text(0.5, 0.5, "No gate_evaluation records", ha="center", va="center", color=_OI_SLATE)

    # Right: Effective rank telemetry (Mode 1 matched vs Mode 2 matched)
    if universes:
        x = np.arange(len(universes), dtype=np.float64)
        m1_ranks = []
        m2_ranks = []
        collapsed_any = []
        for u in universes:
            wdata = _as_map(worlds.get(u))
            m1c = _as_map(_as_map(wdata.get("mode1")).get("conditions"))
            m1_key = "matched_sheaf_hopfield" if "matched_sheaf_hopfield" in m1c else "matched_action_householder"
            h1 = _as_map(_as_map(m1c.get(m1_key)).get("health"))
            h2 = _as_map(_as_map(_as_map(_as_map(wdata.get("mode2")).get("conditions")).get("matched_frozen_substrate")).get("health"))
            r1 = float(_to_float(h1.get("effective_rank"), 0.0) or 0.0)
            r2 = float(_to_float(h2.get("effective_rank"), 0.0) or 0.0)
            m1_ranks.append(r1)
            m2_ranks.append(r2)
            collapsed_any.append(bool(h1.get("is_collapsed", False)) or bool(h2.get("is_collapsed", False)))

        w_bar = 0.34
        b1 = ax_h.bar(x - w_bar / 2.0, m1_ranks, width=w_bar, label="Mode 1 Matched", color=_OI_BLUE, zorder=3)
        b2 = ax_h.bar(x + w_bar / 2.0, m2_ranks, width=w_bar, label="Mode 2 Matched", color=_OI_SKY, zorder=3)
        ymax_h = max(max(m1_ranks + m2_ranks, default=10.0) * 1.24, 5.0)
        for bars in (b1, b2):
            for bar in bars:
                v = float(bar.get_height())
                ax_h.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + ymax_h * 0.02,
                    _fmt_num(v, 1),
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color=_OI_DARK,
                )
        ax_h.set_xticks(x)
        labels = [
            f"{_disp_universe(u)}\n({'COLLAPSE' if collapsed_any[i] else 'OK'})"
            for i, u in enumerate(universes)
        ]
        ax_h.set_xticklabels(labels, fontsize=8.8)
        ax_h.set_ylim(0.0, ymax_h)
        ax_h.set_ylabel("Effective Rank (P-4 Health)", fontsize=9.5)
        ax_h.set_title("B. Representation Health (Effective Rank & Collapse Audit)", fontsize=11, fontweight="bold")
        ax_h.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
        _style_axis(ax_h)
    else:
        ax_h.set_axis_off()

    rev = str(summary.get("phase_revision", "G-0"))
    fig.suptitle(f"Phase {rev} Governance: Mechanical Gates & Representation Health", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _summarize_gate_detail(gid: str, gd: Mapping[str, Any]) -> str:
    if gid == "G0-1":
        return (
            f"Mode1: {gd.get('mode1_causal_wins', '?')}/15 | "
            f"Mode2: {gd.get('mode2_causal_wins', '?')}/15 | "
            f"Oracle>Rand: {gd.get('oracle_gt_random_worlds', '?')}/5"
        )
    if gid == "G0-2":
        return (
            f"Mean dRaw: {_fmt_num(gd.get('mean_mode1_delta_r2_vs_raw'), 3, signed=True)} (>=0.05) | "
            f"Mode2 Cont: {_fmt_num(gd.get('mean_mode2_continuous_direct_r2'), 3)} (>=0.70)"
        )
    if gid == "G0-3":
        return (
            f"Mod: {_fmt_num(gd.get('modular_householder_acc'), 3)} (d={_fmt_num(gd.get('modular_delta_vs_scalar'), 3, signed=True)}) | "
            f"Dyck: {_fmt_num(gd.get('dyck_householder_exact'), 3)} (d={_fmt_num(gd.get('dyck_delta_vs_scalar'), 3, signed=True)})"
        )
    if gid == "G0-4":
        return (
            f"Max Lat: {_fmt_num(gd.get('max_latency_ratio_vs_transformer'), 2)}x (<=2.0x) | "
            f"Mean: {_fmt_num(gd.get('mean_latency_ratio_vs_transformer'), 2)}x | "
            f"Safetensors0: {gd.get('safetensors_exact_roundtrip', '?')}"
        )
    return f"passed={gd.get('passed', '?')}"


# ---------------------------------------------------------------------------
# Standalone HTML Report Generator
# ---------------------------------------------------------------------------


def render_direct_ghost_report(
    summary_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Render all PNG figures and standalone base64-embedded ``report.html`` strictly read-only."""
    src_path = Path(summary_path)
    summary = _load_summary(src_path)
    out_dir = src_path.parent if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1 = render_fig1_mode1(summary, out_dir / "fig1_mode1_causal_breakthrough.png")
    fig2 = render_fig2_mode2_and_ofat(summary, out_dir / "fig2_mode2_causal_and_tf.png")
    fig3 = render_fig3_latency_and_params(summary, out_dir / "fig3_latency_and_params.png")
    fig4 = render_fig4_gates_and_health(summary, out_dir / "fig4_gates_and_health.png")

    html_path = out_dir / "report.html"
    html_text = _build_html_report(summary, [fig1, fig2, fig3, fig4])
    html_path.write_text(html_text, encoding="utf-8")

    return {
        "report_html": html_path,
        "fig1_mode1": fig1,
        "fig2_mode2_ofat": fig2,
        "fig3_latency_params": fig3,
        "fig4_gates_health": fig4,
    }


def _build_html_report(summary: Mapping[str, Any], figure_paths: Sequence[Path]) -> str:
    rev = html.escape(str(summary.get("phase_revision", "G-0")))
    schema = html.escape(str(summary.get("schema_version", "unknown")))
    rt = _as_map(summary.get("runtime"))
    device = html.escape(str(rt.get("device", "unknown")))
    elapsed = _fmt_num(summary.get("elapsed_seconds"), 2)
    ge = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(ge.get("gates"))
    verdict = str(ge.get("overall_verdict", "N/A")).upper()
    n_pass = _fmt(ge.get("n_gates_passed"))
    n_tot = _fmt(ge.get("n_gates_total"))
    worlds = _as_map(summary.get("worlds"))
    universes = _ordered_universes(summary)
    audits = _as_map(summary.get("g05_audits"))
    sf = _as_map(summary.get("safetensors_audit"))

    # Mode 1 table rows
    m1_rows: list[str] = []
    for u in universes:
        wd = _as_map(worlds.get(u))
        m1 = _as_map(wd.get("mode1"))
        conds = _as_map(m1.get("conditions"))
        mkey = "matched_sheaf_hopfield" if "matched_sheaf_hopfield" in conds else "matched_action_householder"
        matched = _as_map(conds.get(mkey))
        raw = _as_map(conds.get("raw_input_kernel"))
        sc = _as_map(conds.get("scalar_diffusion"))
        deg = _as_map(conds.get("rewired_deg"))
        er = _as_map(conds.get("rewired_er"))
        sw = _as_map(conds.get("swapped"))
        comm = _to_raw_float(wd.get("commutator_norm"))
        comm_str = "—" if comm is None else (f"{comm:.2e}" if comm < 1e-2 else f"{comm:.2f}")
        m1_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(_disp_universe(u))}</strong></td>"
            f"<td>{html.escape(str(m1.get('metric_name', '')))}</td>"
            f"<td><strong>{_fmt_num(matched.get('direct_metric'), 4)}</strong> / {_fmt_num(matched.get('probe_metric'), 4)}</td>"
            f"<td>{_fmt_num(raw.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(m1.get('delta_vs_raw_input_kernel'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(sc.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(deg.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(er.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(sw.get('direct_metric'), 4)}</td>"
            f"<td>{comm_str}</td>"
            f"<td>{_fmt(m1.get('n_causal_wins'))}/3</td>"
            "</tr>"
        )

    # Mode 2 table rows
    m2_rows: list[str] = []
    for u in universes:
        wd = _as_map(worlds.get(u))
        m2 = _as_map(wd.get("mode2"))
        conds = _as_map(m2.get("conditions"))
        matched = _as_map(conds.get("matched_frozen_substrate"))
        deg = _as_map(conds.get("rewired_deg_substrate"))
        er = _as_map(conds.get("rewired_er_substrate"))
        sw = _as_map(conds.get("swapped_substrate"))
        tf = _as_map(conds.get("vanilla_transformer"))
        lat = _as_map(m2.get("latency_telemetry"))
        bp = _as_map(matched.get("param_counts")).get("trainable_boundary_params")
        tp = _as_map(tf.get("param_counts")).get("total_trainable_params")
        m2_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(_disp_universe(u))}</strong></td>"
            f"<td><strong>{_fmt_num(matched.get('direct_metric'), 4)}</strong> / {_fmt_num(matched.get('probe_metric'), 4)}</td>"
            f"<td>{_fmt_num(deg.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(er.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(sw.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt_num(tf.get('direct_metric'), 4)}</td>"
            f"<td>{_fmt(bp)} / {_fmt(tp)}</td>"
            f"<td>{_fmt_num(lat.get('ghost_substrate_ms_per_batch'), 2)} / {_fmt_num(lat.get('vanilla_transformer_ms_per_batch'), 2)} ms "
            f"(<strong>{_fmt_num(lat.get('latency_ratio_vs_transformer'), 2)}x</strong>)</td>"
            f"<td>{_fmt(m2.get('n_causal_wins'))}/3</td>"
            "</tr>"
        )

    # Gate rows
    gate_rows: list[str] = []
    for gid in ("G0-1", "G0-2", "G0-3", "G0-4"):
        if gid not in gates:
            continue
        gd = _as_map(gates.get(gid))
        gate_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(gid)}</strong></td>"
            f"<td>{_status_badge(gd)}</td>"
            f"<td>{html.escape(str(gd.get('name', '')))}</td>"
            f"<td>{html.escape(_summarize_gate_detail(gid, gd))}</td>"
            "</tr>"
        )

    # G-0.5 Exact Equivalence & OFAT summary
    equiv_map = _as_map(audits.get("exact_equivalence_max_abs_diff"))
    equiv_items = "".join(
        f"<li><code>{html.escape(str(k))}</code>: <code>{float(v):.2e}</code></li>"
        for k, v in equiv_map.items()
        if _to_float(v) is not None
    )
    equiv_html = (
        f"<div class='card'><h3>Exact Equivalence &amp; Safetensors Audit</h3><ul>"
        f"<li><code>safetensors_exact_zero_roundtrip</code>: <strong>{html.escape(str(sf.get('exact_zero_roundtrip', 'N/A')))}</strong></li>"
        f"<li><code>all_exact_equivalent_lt_1e5</code>: <strong>{html.escape(str(audits.get('all_exact_equivalent_lt_1e5', 'N/A')))}</strong></li>"
        f"{equiv_items}</ul></div>"
        if (equiv_items or sf)
        else ""
    )

    fig_blocks: list[str] = []
    captions = [
        "Figure 1: Mode 1 Pure 0-Backprop Direct-on-Ghost Execution across Continuous/Graph and Discrete Non-Commutative Universes.",
        "Figure 2: Mode 2 Frozen Ghost Substrate Trunk Replacement and G-0.5 OFAT Ablations (Bypass Suppression & Hopfield Readout).",
        "Figure 3: Hardware-Lottery CPU Batched Latency Gate (<= 2.0x) and Thin Boundary Parameter Footprint.",
        "Figure 4: Pre-Registered Mechanical Gate Scorecard and Representation Health (Effective Rank & Collapse Audit).",
    ]
    for fpath, cap in zip(figure_paths, captions):
        b64 = _encode_png_base64(fpath)
        fig_blocks.append(
            f"<figure><img src='data:image/png;base64,{b64}' alt='{html.escape(cap)}' />"
            f"<figcaption>{html.escape(cap)}</figcaption></figure>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Project Ghost — Phase {rev} Direct-on-Ghost Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1220px; color: #1e293b; background: #f8fafc; padding: 0 18px; }}
h1, h2, h3 {{ color: #0f172a; }}
.header {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; }}
.meta {{ color: #475569; font-size: 0.92rem; margin-top: 6px; }}
.badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; color: white; }}
.badge.pass {{ background: {_OI_GREEN}; }}
.badge.partial {{ background: {_OI_ORANGE}; }}
.badge.fail {{ background: {_OI_VERMILION}; }}
.badge.na {{ background: {_OI_SLATE}; }}
.card {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; margin-top: 8px; }}
th, td {{ border: 1px solid #e2e8f0; padding: 7px 9px; text-align: center; }}
th {{ background: #f1f5f9; color: #0f172a; }}
td:first-child {{ text-align: left; }}
figure {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; margin: 0 0 18px 0; text-align: center; }}
figure img {{ max-width: 100%; height: auto; border-radius: 4px; }}
figcaption {{ color: #475569; font-size: 0.88rem; margin-top: 8px; }}
code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<div class="header">
  <h1>Project Ghost — Phase {rev} Direct-on-Ghost Execution Report {_status_badge(verdict)}</h1>
  <div class="meta">
    Schema: <code>{schema}</code> | Device: <code>{device}</code> | Elapsed: <strong>{elapsed}s</strong> |
    Gates Passed: <strong>{n_pass}/{n_tot}</strong>
  </div>
</div>

<div class="card">
  <h2>Pre-Registered Gate Summary</h2>
  <table>
    <thead><tr><th>Gate</th><th>Status</th><th>Description</th><th>Observed vs Threshold</th></tr></thead>
    <tbody>{''.join(gate_rows)}</tbody>
  </table>
</div>

{''.join(fig_blocks)}

<div class="card">
  <h2>Mode 1: Pure 0-Backprop Direct-on-Ghost Telemetry</h2>
  <table>
    <thead>
      <tr>
        <th>Universe</th><th>Metric</th><th>Matched (Direct / Probe)</th><th>Raw Kernel</th>
        <th>&Delta; vs Raw</th><th>Scalar Diff</th><th>Rewired Deg</th><th>Rewired ER</th>
        <th>Swapped</th><th>Commutator</th><th>Wins</th>
      </tr>
    </thead>
    <tbody>{''.join(m1_rows)}</tbody>
  </table>
</div>

<div class="card">
  <h2>Mode 2: Frozen Ghost Substrate Trunk Replacement Telemetry</h2>
  <table>
    <thead>
      <tr>
        <th>Universe</th><th>Matched (Direct / Probe)</th><th>Rewired Deg</th><th>Rewired ER</th>
        <th>Swapped</th><th>Vanilla TF</th><th>Params (Boundary / TF)</th><th>Latency (Ghost / TF)</th><th>Wins</th>
      </tr>
    </thead>
    <tbody>{''.join(m2_rows)}</tbody>
  </table>
</div>

{equiv_html}

</body>
</html>
"""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Phase G-0 / G-0.5 Direct-on-Ghost PNG figures and standalone report.html."
    )
    parser.add_argument(
        "--summary",
        type=str,
        default="artifacts/exp14_g0_direct_ghost_exec/summary.json",
        help="Path to exp14 summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for PNGs and report.html (defaults to summary.json parent dir).",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (never mutates summary.json or checkpoints).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    outputs = render_direct_ghost_report(args.summary, args.output_dir)
    print(f"Rendered report -> {outputs['report_html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
