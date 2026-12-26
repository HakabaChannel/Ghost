"""Batch R2W5-C World #5 Dyck-k / DFA OOD visualization & HTML report builder.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both full ``exp11_dyck_ood_v1`` summaries and minimal/legacy payloads
gracefully (R-7).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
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

_ROLE_ORDER: tuple[str, ...] = (
    "corpus",
    "ladder_shallow",
    "holdout_deep",
    "holdout_shallow",
    "dfa_contrast",
)
_ROLE_LABELS: dict[str, str] = {
    "corpus": "Corpus",
    "ladder_shallow": "Ladder Shallow",
    "holdout_deep": "Holdout Deep",
    "holdout_shallow": "Holdout Shallow",
    "dfa_contrast": "DFA Contrast",
}
_ROLE_COLORS: dict[str, str] = {
    "corpus": _OI_BLUE,
    "ladder_shallow": _OI_SKY,
    "holdout_deep": _OI_GREEN,
    "holdout_shallow": _OI_ORANGE,
    "dfa_contrast": _OI_PURPLE,
}
_BODY_ORDER: tuple[str, ...] = ("transformer", "gru", "pair_cnn")
_BODY_DISPLAY: dict[str, str] = {
    "transformer": "Transformer",
    "gru": "GRU",
    "pair_cnn": "PairCNN",
}
_CLUSTER_ORDER_4W: tuple[str, ...] = ("pendulum", "lorenz", "modular", "maze")
_CLUSTER_ORDER_5W: tuple[str, ...] = ("pendulum", "lorenz", "modular", "maze", "dyck")
_GATE_ORDER: tuple[str, ...] = (
    "R2W5B-G1",
    "R2W5B-G2",
    "R2W5B-G3",
    "R2W5B-G4",
    "R2W5B-G5",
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
    return fv if math.isfinite(fv) else default


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Pure-NumPy average-tie rank computation (no scipy)."""
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Spearman rank correlation in pure NumPy without scipy."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return None
    rx = _rankdata(xa)
    ry = _rankdata(ya)
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 0.0:
        return None
    return float(np.sum(dx * dy) / denom)


def _short_world(name: str) -> str:
    return (
        name.replace("holdout_dyck_", "HO:")
        .replace("dyck_", "")
        .replace("dfa_", "DFA:")
    )


def _short_cluster(name: Any) -> str:
    s = str(name or "N/A")
    return {
        "pendulum": "pen",
        "lorenz": "lor",
        "modular": "mod",
        "maze": "maz",
        "dyck": "dyck",
    }.get(s, s)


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
    return f'<span class="badge info">{esc}</span>'


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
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


def _sorted_worlds(sec1: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    role_idx = {r: i for i, r in enumerate(_ROLE_ORDER)}
    items = [(str(k), _as_map(v)) for k, v in sec1.items() if isinstance(v, Mapping)]
    items.sort(key=lambda kv: (role_idx.get(str(kv[1].get("role", "")), 99), kv[0]))
    return items


def _build_dynamic_caveats(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Build conditional caveat banners strictly from live ``summary`` values."""
    caveats: list[tuple[str, str]] = []
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    sec3 = _as_map(summary.get("section3_4w_to_5w_closure"))

    # 1. Worlds with consensus mean_degree < 7.0
    low_deg_worlds: list[tuple[str, float]] = []
    for wk, w_entry in _sorted_worlds(sec1):
        deg = _to_float(_as_map(_as_map(w_entry.get("consensus_ghost")).get("stats")).get("mean_degree"))
        if deg is not None and deg < 7.0:
            low_deg_worlds.append((wk, deg))
    if low_deg_worlds:
        detail_list = ", ".join(f"{html.escape(wk)} (deg={_fmt_num(d, 2)})" for wk, d in low_deg_worlds)
        caveats.append(
            (
                "Consensus Degree Below 7.0 Threshold",
                f"{len(low_deg_worlds)} world(s) recorded consensus mean_degree &lt; 7.0: {detail_list}.",
            )
        )

    # 2. Broken Noise 5W rejection leaks
    bn = _as_map(sec3.get("broken_noise_5w"))
    bn_items = [_as_map(x) for x in _as_list(bn.get("items"))]
    bn_leaks = [
        it
        for it in bn_items
        if str(_as_map(it.get("score_5w")).get("quadrant", "")) not in ("", "broken_noise")
        or bool(_as_map(it.get("score_5w")).get("is_structured", False))
    ]
    if bn_leaks:
        leak_desc = ", ".join(
            f"{html.escape(str(it.get('tag', '?')))} "
            f"(z={_fmt_num(_as_map(it.get('score_5w')).get('struct_z_score'), 2)}, "
            f"q={html.escape(str(_as_map(it.get('score_5w')).get('quadrant', 'N/A')))})"
            for it in bn_leaks
        )
        n_q = _to_float(bn.get("n_quadrant_broken_noise"))
        n_t = _to_float(bn.get("n_total"))
        ratio_txt = f" ({int(n_q)}/{int(n_t)} rejected)" if n_q is not None and n_t is not None else ""
        caveats.append(
            (
                "Broken Noise 5W Rejection Leak",
                f"{len(bn_leaks)} rewired control(s) escaped broken_noise classification{ratio_txt}: {leak_desc}.",
            )
        )

    # 3. DFA contrast consensus absorbed into known_in_atlas under 5W Atlas
    dfa_map = _as_map(sec3.get("dfa_contrasts"))
    absorbed_dfa: list[str] = []
    for dk, dv in sorted(dfa_map.items()):
        dm = _as_map(dv)
        c5 = _as_map(dm.get("consensus_5w"))
        g5 = _as_map(dm.get("gt_5w"))
        if str(c5.get("quadrant", "")) == "known_in_atlas":
            absorbed_dfa.append(
                f"{html.escape(str(dk))} (cons 5W={_fmt_num(c5.get('atlas_ood_ratio'), 3)} "
                f"{html.escape(str(c5.get('closest_cluster', 'N/A')))}, "
                f"GT 5W={_fmt_num(g5.get('atlas_ood_ratio'), 3)} "
                f"{html.escape(str(g5.get('quadrant', 'N/A')))})"
            )
    if absorbed_dfa:
        caveats.append(
            (
                "DFA Consensus Resolution Boundary (5W Atlas)",
                "Consensus ghosts for cross-automaton DFA contrast(s) were absorbed into "
                f"known_in_atlas on the 5W Atlas: {', '.join(absorbed_dfa)}.",
            )
        )

    return caveats


# ---------------------------------------------------------------------------
# Figure 1: Dyck-k / DFA Bodies & 3-Body Consensus Ghost Audit
# ---------------------------------------------------------------------------


def plot_dyck_bodies_and_consensus(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 2x2 overview of 3-body exact match, consensus alignment, degree health, and selected layers."""
    out = _ensure_parent(output_path)
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    worlds = _sorted_worlds(sec1)

    fig = plt.figure(figsize=(16.5, 11.0), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.25], height_ratios=[1.25, 1.0], hspace=0.40, wspace=0.34)
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_al = fig.add_subplot(gs[0, 1])
    ax_dg = fig.add_subplot(gs[1, 0])
    ax_ly = fig.add_subplot(gs[1, 1])

    title = "World #5 (Dyck-k / DFA) — 3-Body Performance, Consensus Alignment & Graph Health"
    if not worlds:
        _draw_placeholder(ax_hm, "(A) 3-Body Exact Match Accuracy", "No section1_worlds_and_bodies data")
        _draw_placeholder(ax_al, "(B) Consensus vs Raw & Rewired Null", "No section1_worlds_and_bodies data")
        _draw_placeholder(ax_dg, "(C) Consensus Graph Mean Degree", "No section1_worlds_and_bodies data")
        _draw_placeholder(ax_ly, "(D) Selected Layers & Health Summary", "No section1_worlds_and_bodies data")
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    w_names = [wk for wk, _ in worlds]
    w_labels = [_short_world(wk) for wk in w_names]
    n_w = len(worlds)

    # ---- Panel (A): Exact Match Heatmap ----
    mat = np.full((n_w, len(_BODY_ORDER)), np.nan, dtype=np.float64)
    slot_vals: list[float] = []
    oracle_ok = 0
    oracle_tot = 0
    ov_zero = 0
    for i, (_, wd) in enumerate(worlds):
        if _to_float(wd.get("string_overlap_rate")) == 0.0:
            ov_zero += 1
        bodies = _as_map(wd.get("bodies"))
        for j, bk in enumerate(_BODY_ORDER):
            b = _as_map(bodies.get(bk))
            em = _to_float(_as_map(b.get("eval_metrics")).get("exact_match_acc"))
            sl = _to_float(_as_map(b.get("eval_metrics")).get("slot_acc"))
            if em is not None:
                mat[i, j] = em
            if sl is not None:
                slot_vals.append(sl)
            ovp = _as_map(b.get("oracle_vs_random_probe"))
            if "oracle_gt_random_exact" in ovp:
                oracle_tot += 1
                if bool(ovp.get("oracle_gt_random_exact")):
                    oracle_ok += 1

    valid_vals = mat[np.isfinite(mat)]
    vmin = float(min(0.65, np.min(valid_vals))) if valid_vals.size else 0.0
    vmax = 1.0
    im = ax_hm.imshow(mat, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax_hm.set_xticks(range(len(_BODY_ORDER)))
    ax_hm.set_xticklabels([_BODY_DISPLAY[b] for b in _BODY_ORDER], fontsize=8.8, fontweight="bold")
    ax_hm.set_yticks(range(n_w))
    ax_hm.set_yticklabels(w_labels, fontsize=7.6)
    ax_hm.set_title("(A) 3-Body Exact Match Accuracy (Gate ≥ 0.85)", fontsize=10.8, fontweight="bold", pad=9)
    for i in range(n_w):
        for j in range(len(_BODY_ORDER)):
            val = mat[i, j]
            if np.isfinite(val):
                txt_col = "#0f172a" if val > (vmin + 0.55 * (vmax - vmin)) else "#f8fafc"
                ax_hm.text(j, i, _fmt_num(val, 3), ha="center", va="center", fontsize=6.8, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("exact_match_acc", fontsize=8.2)

    # ---- Panel (B): Consensus Calibrated Alignment vs max(Raw) & max(Null) ----
    y_pos = np.arange(n_w, dtype=np.float64)
    cons_cal, raw_cal, null_cal, role_cols = [], [], [], []
    beat_both = 0
    for _, wd in worlds:
        cg = _as_map(wd.get("consensus_ghost"))
        c_v = _to_float(cg.get("calibrated_alignment"), 0.0) or 0.0
        r_v = _to_float(wd.get("max_raw_view_calibrated_alignment"), 0.0) or 0.0
        n_v = _to_float(_as_map(wd.get("rewired_nulls")).get("max_null_calibrated_alignment"), 0.0) or 0.0
        cons_cal.append(c_v)
        raw_cal.append(r_v)
        null_cal.append(n_v)
        role_cols.append(_ROLE_COLORS.get(str(wd.get("role", "")), _OI_SLATE))
        if c_v > r_v and c_v > n_v:
            beat_both += 1

    bh = 0.62
    ax_al.barh(y_pos, cons_cal, height=bh, color=role_cols, edgecolor="#0f172a", linewidth=0.5, alpha=0.90)
    ax_al.scatter(raw_cal, y_pos, color=_OI_ORANGE, marker="D", s=28, edgecolor="#0f172a", linewidth=0.5, zorder=5, label="max(Raw 3 Views)")
    ax_al.scatter(null_cal, y_pos, color=_OI_VERMILION, marker="x", s=34, linewidth=1.3, zorder=6, label="max(Rewired Null)")
    ax_al.axvline(0.0, color="#475569", linewidth=0.8)
    ax_al.invert_yaxis()
    ax_al.set_yticks(y_pos)
    ax_al.set_yticklabels(w_labels, fontsize=7.6)
    ax_al.set_xlim(min(0.0, min(null_cal, default=0.0) - 0.01), max(0.46, max(cons_cal, default=0.35) + 0.14))
    ax_al.set_xlabel("Calibrated Alignment", fontsize=9.2, fontweight="bold")
    ax_al.set_title(
        f"(B) Consensus vs Raw & Rewired Null [{beat_both}/{n_w} beat both]",
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax_al.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_al.spines["top"].set_visible(False)
    ax_al.spines["right"].set_visible(False)
    seen_roles = []
    for _, wd in worlds:
        r = str(wd.get("role", ""))
        if r in _ROLE_COLORS and r not in seen_roles:
            seen_roles.append(r)
    role_handles = [
        Patch(facecolor=_ROLE_COLORS[r], edgecolor="#0f172a", linewidth=0.5, label=_ROLE_LABELS.get(r, r))
        for r in seen_roles
    ]
    h_sc, l_sc = ax_al.get_legend_handles_labels()
    ax_al.legend(
        role_handles + h_sc,
        [h.get_label() for h in role_handles] + l_sc,
        loc="center right",
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
    )

    # ---- Panel (C): Consensus Mean Degree vs 7.0 Threshold ----
    degs = [
        _to_float(_as_map(_as_map(wd.get("consensus_ghost")).get("stats")).get("mean_degree"), 0.0) or 0.0
        for _, wd in worlds
    ]
    lccs = [
        _to_float(_as_map(_as_map(wd.get("consensus_ghost")).get("stats")).get("lcc_ratio"), 0.0) or 0.0
        for _, wd in worlds
    ]
    isos = [
        _to_float(_as_map(_as_map(wd.get("consensus_ghost")).get("stats")).get("isolated_ratio"), 0.0) or 0.0
        for _, wd in worlds
    ]
    deg_colors = [_OI_VERMILION if d < 7.0 else _OI_BLUE for d in degs]
    x_pos = np.arange(n_w, dtype=np.float64)
    bars = ax_dg.bar(x_pos, degs, width=0.68, color=deg_colors, edgecolor="#0f172a", linewidth=0.5)
    ax_dg.axhline(7.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Gate threshold = 7.0")
    for bar, d in zip(bars, degs):
        ax_dg.text(
            bar.get_x() + bar.get_width() / 2.0,
            d + 0.14,
            _fmt_num(d, 2),
            ha="center",
            va="bottom",
            fontsize=6.4,
            rotation=90,
            color="#991b1b" if d < 7.0 else "#0f172a",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.4},
        )
    n_low_deg = sum(1 for d in degs if d < 7.0)
    ax_dg.set_ylim(0.0, max(10.8, max(degs, default=8.0) + 2.4))
    ax_dg.set_xticks(x_pos)
    ax_dg.set_xticklabels(w_labels, fontsize=6.9, rotation=48, ha="right")
    ax_dg.set_ylabel("Consensus mean_degree", fontsize=9.2, fontweight="bold")
    ax_dg.set_title(
        f"(C) Consensus Graph Health ({n_w - n_low_deg}/{n_w} mean_degree ≥ 7.0)",
        fontsize=10.8,
        fontweight="bold",
        pad=9,
    )
    ax_dg.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_dg.spines["top"].set_visible(False)
    ax_dg.spines["right"].set_visible(False)
    leg_dg = [
        Patch(facecolor=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="deg ≥ 7.0"),
        Patch(facecolor=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.5, label="deg < 7.0"),
    ]
    hd, ld = ax_dg.get_legend_handles_labels()
    ax_dg.legend(leg_dg + hd, ["deg ≥ 7.0", "deg < 7.0"] + ld, loc="upper center", ncol=3, fontsize=7.6, frameon=True, facecolor="white")

    # ---- Panel (D): Selected Layers Distribution & Summary Telemetry ----
    layer_counts: Counter[str] = Counter()
    for _, wd in worlds:
        for lval in _as_map(wd.get("selected_layers")).values():
            layer_counts[str(lval)] += 1
    if layer_counts:
        l_items = sorted(layer_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lk = [k for k, _ in l_items]
        lv = [v for _, v in l_items]
        lx = np.arange(len(lk), dtype=np.float64)
        lb = ax_ly.bar(lx, lv, width=0.52, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.6)
        for bar, cnt in zip(lb, lv):
            ax_ly.text(bar.get_x() + bar.get_width() / 2.0, cnt + 0.8, str(cnt), ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        ax_ly.set_xticks(lx)
        ax_ly.set_xticklabels(lk, fontsize=9.0, fontweight="bold")
        ax_ly.set_ylim(0.0, max(lv) * 1.32 + 4.0)
        ax_ly.set_ylabel("Body Count", fontsize=9.2, fontweight="bold")
        ax_ly.set_title("(D) Selected Representation Layers & Summary", fontsize=10.8, fontweight="bold", pad=9)
        ax_ly.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_ly.spines["top"].set_visible(False)
        ax_ly.spines["right"].set_visible(False)
    else:
        _draw_placeholder(ax_ly, "(D) Selected Representation Layers", "selected_layers unavailable")

    dyck_worlds = [(wk, wd) for wk, wd in worlds if bool(wd.get("is_dyck", False))]
    dyck_em_vals = [
        em
        for _, wd in dyck_worlds
        for bk in _BODY_ORDER
        for em in [_to_float(_as_map(_as_map(_as_map(wd.get("bodies")).get(bk)).get("eval_metrics")).get("exact_match_acc"))]
        if em is not None
    ]
    summary_lines = [
        f"Worlds: {n_w} ({len(dyck_worlds)} Dyck, {n_w - len(dyck_worlds)} DFA)",
        f"Zero String Overlap: {ov_zero}/{n_w}",
        f"Min Dyck exact_match: {_fmt_num(min(dyck_em_vals), 4) if dyck_em_vals else 'N/A'}",
        f"Min slot_acc (all): {_fmt_num(min(slot_vals), 4) if slot_vals else 'N/A'}",
        f"Oracle > Random: {oracle_ok}/{oracle_tot}",
        f"LCC min={_fmt_num(min(lccs), 2)} | iso max={_fmt_num(max(isos), 2)}",
    ]
    ax_ly.text(
        0.97,
        0.95,
        "\n".join(summary_lines),
        transform=ax_ly.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(title, fontsize=13.6, fontweight="bold", y=0.985)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Depth Phase Transition & min_agreement Sensitivity
# ---------------------------------------------------------------------------


def plot_depth_phase_transition_and_sensitivity(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 2x2 depth ladder OOD ratios, block decomposition, and 0.60 vs 0.66 sensitivity."""
    out = _ensure_parent(output_path)
    sec2 = _as_map(summary.get("section2_depth_phase_transition"))
    rows = [_as_map(r) for r in _as_list(sec2.get("rows"))]
    sens_rows = [_as_map(r) for r in _as_list(sec2.get("sensitivity_060_vs_066"))]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(hspace=0.38, wspace=0.28)
    ax_pt, ax_blk, ax_sdeg, ax_sood = axes.ravel()
    title = "Depth Phase Transition (D=4..8, 4W Atlas) & min_agreement Sensitivity (0.60 vs 0.66)"

    if not rows:
        _draw_placeholder(ax_pt, "(A) Depth Ladder 4W OOD Ratio", "No section2_depth_phase_transition rows")
        _draw_placeholder(ax_blk, "(B) Local vs Geodesic Block Ratios", "No block decomposition rows")
    else:
        rows_s = sorted(rows, key=lambda r: _to_float(r.get("max_depth"), 0.0) or 0.0)
        depths = [_to_float(r.get("max_depth"), 0.0) or 0.0 for r in rows_s]
        xlabels = [
            f"D={_fmt_num(r.get('max_depth'), 0)}\n(K={_fmt_num(r.get('n_types'), 0)})"
            for r in rows_s
        ]
        gt_atlas = [_to_float(_as_map(r.get("gt_4w")).get("atlas_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        cs_atlas = [_to_float(_as_map(r.get("consensus_4w")).get("atlas_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        cs_geo = [_to_float(_as_map(r.get("consensus_4w")).get("geodesic_block_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        cs_loc = [_to_float(_as_map(r.get("consensus_4w")).get("local_block_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        gt_loc = [_to_float(_as_map(r.get("gt_4w")).get("local_block_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        gt_geo = [_to_float(_as_map(r.get("gt_4w")).get("geodesic_block_ood_ratio"), 0.0) or 0.0 for r in rows_s]

        rho_gt = _to_float(sec2.get("spearman_rho_gt_atlas_4w"))
        if rho_gt is None:
            rho_gt = _spearman_rho(depths, gt_atlas)
        rho_cs = _to_float(sec2.get("spearman_rho_consensus_atlas_4w"))
        if rho_cs is None:
            rho_cs = _spearman_rho(depths, cs_atlas)
        rho_cg = _to_float(sec2.get("spearman_rho_consensus_geo_4w"))
        if rho_cg is None:
            rho_cg = _spearman_rho(depths, cs_geo)

        # Panel (A)
        ax_pt.plot(depths, gt_atlas, color=_OI_VERMILION, marker="D", markersize=7, linewidth=2.2,
                   label=f"GT 4W atlas (ρ={_fmt_num(rho_gt, 3)})")
        ax_pt.plot(depths, cs_atlas, color=_OI_BLUE, marker="o", markersize=7, linewidth=2.2,
                   label=f"Consensus 4W atlas (ρ={_fmt_num(rho_cs, 3)})")
        ax_pt.plot(depths, cs_geo, color=_OI_GREEN, marker="^", markersize=6.5, linewidth=1.8, linestyle="--",
                   label=f"Consensus 4W geo (ρ={_fmt_num(rho_cg, 3)})")
        ax_pt.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        for idx_c, (d, v) in enumerate(zip(depths, cs_atlas)):
            # Place below point when GT is close above; keep above at D=4 where geo sits below
            c_off = (0, 9) if (idx_c == 0 and gt_atlas[idx_c] - v > 2.0) else (0, -15)
            ax_pt.annotate(
                _fmt_num(v, 2),
                (d, v),
                textcoords="offset points",
                xytext=c_off,
                ha="center",
                fontsize=7.5,
                color=_OI_BLUE,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.4},
            )
        for d, v in zip(depths, gt_atlas):
            ax_pt.annotate(
                _fmt_num(v, 2),
                (d, v),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=7.4,
                color=_OI_VERMILION,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.4},
            )
        ax_pt.set_ylim(0.0, max(9.6, max(gt_atlas + cs_atlas, default=2.5) * 1.15))
        ax_pt.set_xticks(depths)
        ax_pt.set_xticklabels(xlabels, fontsize=8.4)
        ax_pt.set_ylabel("4W Atlas OOD Ratio", fontsize=9.2, fontweight="bold")
        ax_pt.set_title("(A) Depth Ladder 4W OOD Ratio (GT vs Consensus)", fontsize=10.8, fontweight="bold", pad=9)
        ax_pt.grid(True, linestyle="--", alpha=0.35)
        ax_pt.spines["top"].set_visible(False)
        ax_pt.spines["right"].set_visible(False)
        ax_pt.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

        # Panel (B)
        ax_blk.plot(depths, cs_loc, color=_OI_BLUE, marker="o", markersize=6.5, linewidth=2.0, label="Consensus local_block")
        ax_blk.plot(depths, cs_geo, color=_OI_GREEN, marker="^", markersize=6.5, linewidth=2.0, linestyle="--", label="Consensus geodesic_block")
        ax_blk.plot(depths, gt_loc, color=_OI_ORANGE, marker="s", markersize=5.8, linewidth=1.6, linestyle=":", label="GT local_block")
        ax_blk.plot(depths, gt_geo, color=_OI_VERMILION, marker="D", markersize=5.8, linewidth=1.6, linestyle="-.", label="GT geodesic_block")
        ax_blk.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        ax_blk.set_xticks(depths)
        ax_blk.set_xticklabels(xlabels, fontsize=8.4)
        ax_blk.set_ylabel("Block OOD Ratio (4W)", fontsize=9.2, fontweight="bold")
        ax_blk.set_title("(B) Block Decomposition: Local vs Geodesic", fontsize=10.8, fontweight="bold", pad=9)
        ax_blk.grid(True, linestyle="--", alpha=0.35)
        ax_blk.spines["top"].set_visible(False)
        ax_blk.spines["right"].set_visible(False)
        ax_blk.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    # Panels (C) & (D): Sensitivity 0.60 vs 0.66
    if not sens_rows:
        _draw_placeholder(ax_sdeg, "(C) Sensitivity: mean_degree (0.60 vs 0.66)", "No sensitivity_060_vs_066 data")
        _draw_placeholder(ax_sood, "(D) Sensitivity: 4W OOD Ratio (0.60 vs 0.66)", "No sensitivity_060_vs_066 data")
    else:
        ss = sorted(sens_rows, key=lambda r: _to_float(r.get("max_depth"), 0.0) or 0.0)
        sx = np.arange(len(ss), dtype=np.float64)
        s_lbl = [f"D={_fmt_num(r.get('max_depth'), 0)}\n{_short_world(str(r.get('world_key', '')))}" for r in ss]
        d060 = [_to_float(_as_map(r.get("min_agreement_060")).get("mean_degree"), 0.0) or 0.0 for r in ss]
        d066 = [_to_float(_as_map(r.get("min_agreement_066")).get("mean_degree"), 0.0) or 0.0 for r in ss]
        o060 = [_to_float(_as_map(r.get("min_agreement_060")).get("atlas_4w_ood_ratio"), 0.0) or 0.0 for r in ss]
        o066 = [_to_float(_as_map(r.get("min_agreement_066")).get("atlas_4w_ood_ratio"), 0.0) or 0.0 for r in ss]
        bw = 0.36

        b1 = ax_sdeg.bar(sx - bw / 2, d060, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="min_agreement = 0.60")
        b2 = ax_sdeg.bar(sx + bw / 2, d066, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.5, label="min_agreement = 0.66")
        ax_sdeg.axhline(7.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Gate threshold = 7.0")
        for bar, v in zip(list(b1) + list(b2), d060 + d066):
            ax_sdeg.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.12,
                _fmt_num(v, 2),
                ha="center",
                va="bottom",
                fontsize=7.0,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.4},
            )
        ax_sdeg.set_ylim(0.0, max(8.8, max(d060 + d066, default=7.0) + 1.2))
        ax_sdeg.set_xticks(sx)
        ax_sdeg.set_xticklabels(s_lbl, fontsize=7.9)
        ax_sdeg.set_ylabel("mean_degree", fontsize=9.2, fontweight="bold")
        ax_sdeg.set_title("(C) Sensitivity: Consensus mean_degree (0.60 vs 0.66)", fontsize=10.8, fontweight="bold", pad=9)
        ax_sdeg.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_sdeg.spines["top"].set_visible(False)
        ax_sdeg.spines["right"].set_visible(False)
        ax_sdeg.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")

        b3 = ax_sood.bar(sx - bw / 2, o060, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="min_agreement = 0.60")
        b4 = ax_sood.bar(sx + bw / 2, o066, width=bw, color=_OI_PURPLE, edgecolor="#0f172a", linewidth=0.5, label="min_agreement = 0.66")
        ax_sood.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        for bar, v in zip(list(b3) + list(b4), o060 + o066):
            ax_sood.text(bar.get_x() + bar.get_width() / 2, v + 0.03, _fmt_num(v, 2), ha="center", va="bottom", fontsize=7.0)
        ax_sood.set_ylim(0.0, max(2.0, max(o060 + o066, default=1.5) + 0.35))
        ax_sood.set_xticks(sx)
        ax_sood.set_xticklabels(s_lbl, fontsize=7.9)
        ax_sood.set_ylabel("4W Atlas OOD Ratio", fontsize=9.2, fontweight="bold")
        ax_sood.set_title("(D) Sensitivity: 4W OOD Ratio (0.60 vs 0.66)", fontsize=10.8, fontweight="bold", pad=9)
        ax_sood.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_sood.spines["top"].set_visible(False)
        ax_sood.spines["right"].set_visible(False)
        ax_sood.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: 4W -> 5W Atlas Expansion & Fault Closure
# ---------------------------------------------------------------------------


def plot_four_to_five_world_fault_closure(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 2x2 fault closure: 2-axis quadrant map, 4W->5W ratios, thresholds, and known 3W drift."""
    out = _ensure_parent(output_path)
    sec3 = _as_map(summary.get("section3_4w_to_5w_closure"))

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(hspace=0.40, wspace=0.30)
    ax_q, ax_fc, ax_thr, ax_kh = axes.ravel()
    title = "4-World → 5-World Atlas Expansion, Fault Closure & Zero-Drift Verification"

    # ---- Panel (A): Two-Axis OOD Quadrant Map (4W Atlas) ----
    known_items = [_as_map(x) for x in _as_list(_as_map(sec3.get("known_3w_holdout_zero_drift")).get("items"))]
    corp_worlds = _as_map(_as_map(sec3.get("dyck_corpus_4w_detection")).get("worlds"))
    deep_ho = _as_map(sec3.get("unseen_deep_dyck_holdouts"))
    sh_ho = _as_map(sec3.get("unseen_shallow_dyck_holdout"))
    dfa_map = _as_map(sec3.get("dfa_contrasts"))
    bn_items = [_as_map(x) for x in _as_list(_as_map(sec3.get("broken_noise_5w")).get("items"))]

    def _xy_from_scores(score_list: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for sc in score_list:
            xv = _to_float(sc.get("atlas_ood_ratio"))
            yv = _to_float(sc.get("struct_z_score"))
            if xv is not None and yv is not None:
                xs.append(xv)
                ys.append(yv)
        return xs, ys

    g_known = _xy_from_scores([_as_map(it.get("score_4w")) for it in known_items])
    g_corp = _xy_from_scores([_as_map(_as_map(v).get("score_4w")) for v in corp_worlds.values()])
    g_deep = _xy_from_scores([_as_map(_as_map(v).get("score_4w")) for v in deep_ho.values()])
    g_sh = _xy_from_scores([_as_map(_as_map(v).get("score_4w")) for v in sh_ho.values()])
    g_dfa = _xy_from_scores([_as_map(_as_map(v).get("consensus_4w")) for v in dfa_map.values()])
    g_bn = _xy_from_scores([_as_map(it.get("score_5w")) for it in bn_items])

    all_x = g_known[0] + g_corp[0] + g_deep[0] + g_sh[0] + g_dfa[0] + g_bn[0]
    all_y = g_known[1] + g_corp[1] + g_deep[1] + g_sh[1] + g_dfa[1] + g_bn[1]

    if not all_x:
        _draw_placeholder(ax_q, "(A) 2-Axis OOD Quadrant Map (4W Atlas)", "No quadrant data available")
    else:
        z_thr = 3.0
        xmax = max(2.2, max(all_x) * 1.10)
        ymax = max(2500.0, max(all_y) * 3.2)
        ymin = min(-1.0, min(all_y) - 0.5)
        ax_q.set_yscale("symlog", linthresh=3.0)
        ax_q.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, zorder=2)
        ax_q.axhline(z_thr, color="#334155", linestyle="--", linewidth=1.3, zorder=2)
        if g_known[0]:
            ax_q.scatter(g_known[0], g_known[1], c=_OI_GREEN, marker="o", s=62, edgecolor="#0f172a", linewidth=0.6, label=f"Known 3W HO ({len(g_known[0])})", zorder=5)
        if g_corp[0]:
            ax_q.scatter(g_corp[0], g_corp[1], c=_OI_BLUE, marker="s", s=54, edgecolor="#0f172a", linewidth=0.55, label=f"Dyck Corpus ({len(g_corp[0])})", zorder=5)
        if g_deep[0]:
            ax_q.scatter(g_deep[0], g_deep[1], c=_OI_VERMILION, marker="*", s=165, edgecolor="#0f172a", linewidth=0.7, label=f"Deep Holdout ({len(g_deep[0])})", zorder=7)
        if g_sh[0]:
            ax_q.scatter(g_sh[0], g_sh[1], c=_OI_ORANGE, marker="^", s=78, edgecolor="#0f172a", linewidth=0.65, label=f"Shallow HO ({len(g_sh[0])})", zorder=6)
        if g_dfa[0]:
            ax_q.scatter(g_dfa[0], g_dfa[1], c=_OI_PURPLE, marker="D", s=66, edgecolor="#0f172a", linewidth=0.65, label=f"DFA Consensus ({len(g_dfa[0])})", zorder=6)
        if g_bn[0]:
            ax_q.scatter(g_bn[0], g_bn[1], c=_OI_SLATE, marker="x", s=34, linewidth=1.2, label=f"Broken Noise 5W ({len(g_bn[0])})", zorder=4)
        ax_q.set_xlim(0.0, xmax)
        ax_q.set_ylim(ymin, ymax)
        ax_q.text(0.02, 0.96, "Q-I: Known", transform=ax_q.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold", color="#065f46")
        ax_q.text(0.98, 0.96, "Q-II: Unknown Frontier", transform=ax_q.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color="#9a3412")
        ax_q.text(0.98, 0.04, "Q-III: Broken Noise", transform=ax_q.transAxes, ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")
        ax_q.set_xlabel("Axis 1: Atlas OOD Ratio (Threshold = 1.0)", fontsize=9.1, fontweight="bold")
        ax_q.set_ylabel("Axis 2: Struct Z-Score (symlog, Thr = 3.0)", fontsize=9.0, fontweight="bold")
        ax_q.set_title("(A) 2-Axis OOD Quadrant Map (4W Atlas + 5W BN)", fontsize=10.8, fontweight="bold", pad=9)
        ax_q.grid(True, linestyle="--", alpha=0.30)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        ax_q.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel (B): 4W -> 5W Fault Closure Paired Bars ----
    fc_labels: list[str] = []
    fc_4w: list[float] = []
    fc_5w: list[float] = []
    fc_trans: list[str] = []
    for hk, hv in sorted(deep_ho.items()):
        hm = _as_map(hv)
        s4, s5 = _as_map(hm.get("score_4w")), _as_map(hm.get("score_5w"))
        fc_labels.append(_short_world(hk))
        fc_4w.append(_to_float(s4.get("atlas_ood_ratio"), 0.0) or 0.0)
        fc_5w.append(_to_float(s5.get("atlas_ood_ratio"), 0.0) or 0.0)
        fc_trans.append(f"{_short_cluster(s4.get('closest_cluster'))}→{_short_cluster(s5.get('closest_cluster'))}")
    for hk, hv in sorted(sh_ho.items()):
        hm = _as_map(hv)
        s4, s5 = _as_map(hm.get("score_4w")), _as_map(hm.get("score_5w"))
        fc_labels.append(_short_world(hk))
        fc_4w.append(_to_float(s4.get("atlas_ood_ratio"), 0.0) or 0.0)
        fc_5w.append(_to_float(s5.get("atlas_ood_ratio"), 0.0) or 0.0)
        fc_trans.append(f"{_short_cluster(s4.get('closest_cluster'))}→{_short_cluster(s5.get('closest_cluster'))}")
    if corp_worlds:
        c4_list = [_to_float(_as_map(_as_map(v).get("score_4w")).get("atlas_ood_ratio")) for v in corp_worlds.values()]
        c5_list = [_to_float(_as_map(_as_map(v).get("score_5w")).get("atlas_ood_ratio")) for v in corp_worlds.values()]
        c4_ok = [v for v in c4_list if v is not None]
        c5_ok = [v for v in c5_list if v is not None]
        if c4_ok and c5_ok:
            fc_labels.append("Corpus Mean")
            fc_4w.append(float(np.mean(c4_ok)))
            fc_5w.append(float(np.mean(c5_ok)))
            fc_trans.append("→dyck")
    if known_items:
        k4_ok = [_to_float(_as_map(it.get("score_4w")).get("atlas_ood_ratio")) for it in known_items]
        k5_ok = [_to_float(_as_map(it.get("score_5w")).get("atlas_ood_ratio")) for it in known_items]
        k4_v = [v for v in k4_ok if v is not None]
        k5_v = [v for v in k5_ok if v is not None]
        if k4_v and k5_v:
            fc_labels.append("Known 3W Mean")
            fc_4w.append(float(np.mean(k4_v)))
            fc_5w.append(float(np.mean(k5_v)))
            fc_trans.append("Δ=0")

    if not fc_labels:
        _draw_placeholder(ax_fc, "(B) 4W → 5W Fault Closure", "No closure transition data available")
    else:
        fx = np.arange(len(fc_labels), dtype=np.float64)
        bw = 0.36
        b4 = ax_fc.bar(fx - bw / 2, fc_4w, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.55, label="4W Atlas")
        b5 = ax_fc.bar(fx + bw / 2, fc_5w, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="5W Atlas")
        ax_fc.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        for bar, v in zip(list(b4) + list(b5), fc_4w + fc_5w):
            ax_fc.text(bar.get_x() + bar.get_width() / 2, v + 0.025, _fmt_num(v, 2), ha="center", va="bottom", fontsize=6.9)
        for i, tr in enumerate(fc_trans):
            top_y = max(fc_4w[i], fc_5w[i]) + 0.14
            ax_fc.text(i, top_y, tr, ha="center", va="bottom", fontsize=6.7, color="#334155", fontweight="bold")
        ax_fc.set_ylim(0.0, max(2.15, max(fc_4w + fc_5w) + 0.55))
        ax_fc.set_xticks(fx)
        ax_fc.set_xticklabels(fc_labels, fontsize=7.6, rotation=24, ha="right")
        ax_fc.set_ylabel("Atlas OOD Ratio", fontsize=9.1, fontweight="bold")
        ax_fc.set_title("(B) 4W → 5W Fault Closure (Holdouts & Means)", fontsize=10.8, fontweight="bold", pad=9)
        ax_fc.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_fc.spines["top"].set_visible(False)
        ax_fc.spines["right"].set_visible(False)
        ax_fc.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, facecolor="white")

    # ---- Panel (C): Cluster Thresholds (4W vs 5W) ----
    a4 = _as_map(sec3.get("atlas_4w_reconstruction_audit"))
    a5 = _as_map(sec3.get("atlas_5w_expansion_audit"))
    t4_loc = _as_map(a4.get("thresholds_local"))
    t4_geo = _as_map(a4.get("thresholds_geo"))
    t5_loc = _as_map(a5.get("thresholds_5w_local"))
    t5_geo = _as_map(a5.get("thresholds_5w_geo"))
    if not t5_loc and not t5_geo:
        _draw_placeholder(ax_thr, "(C) Cluster Thresholds (4W vs 5W)", "No threshold audit data available")
    else:
        cl_list = [c for c in _CLUSTER_ORDER_5W if c in t5_loc or c in t5_geo or c in t4_loc or c in t4_geo]
        cx = np.arange(len(cl_list), dtype=np.float64)
        bw = 0.20
        v4l = [_to_float(t4_loc.get(c), 0.0) or 0.0 for c in cl_list]
        v5l = [_to_float(t5_loc.get(c), 0.0) or 0.0 for c in cl_list]
        v4g = [_to_float(t4_geo.get(c), 0.0) or 0.0 for c in cl_list]
        v5g = [_to_float(t5_geo.get(c), 0.0) or 0.0 for c in cl_list]
        ax_thr.bar(cx - 1.5 * bw, v4l, width=bw, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.45, label="4W local")
        ax_thr.bar(cx - 0.5 * bw, v5l, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.45, label="5W local")
        ax_thr.bar(cx + 0.5 * bw, v4g, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.45, label="4W geo")
        ax_thr.bar(cx + 1.5 * bw, v5g, width=bw, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.45, label="5W geo")
        drift = _to_float(a5.get("max_existing_4_cluster_threshold_drift"))
        rt_diff = _to_float(a5.get("roundtrip_max_abs_diff"))
        badge_txt = f"Existing-4 max Δ={_fmt_num(drift, 4)} | JSON RT Δ={_fmt_num(rt_diff, 4)}"
        ax_thr.text(0.5, 0.96, badge_txt, transform=ax_thr.transAxes, ha="center", va="top", fontsize=7.8,
                    family="monospace", bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"})
        ax_thr.set_xticks(cx)
        ax_thr.set_xticklabels([c.title() for c in cl_list], fontsize=8.6, fontweight="bold")
        ax_thr.set_ylim(0.0, max(1.45, max(v4l + v5l + v4g + v5g, default=1.0) * 1.25))
        ax_thr.set_ylabel("Cluster Threshold", fontsize=9.1, fontweight="bold")
        ax_thr.set_title("(C) Cluster Thresholds: 4W vs 5W (Independent Scaling)", fontsize=10.8, fontweight="bold", pad=9)
        ax_thr.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_thr.spines["top"].set_visible(False)
        ax_thr.spines["right"].set_visible(False)
        ax_thr.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), ncol=2, fontsize=7.2, frameon=True, facecolor="white")

    # ---- Panel (D): Known 3W Holdout Drift Verification ----
    kh_meta = _as_map(sec3.get("known_3w_holdout_zero_drift"))
    if not known_items:
        _draw_placeholder(ax_kh, "(D) Known 3W Holdout Drift (4W vs 5W)", "No known_3w_holdout_zero_drift items")
    else:
        kx = np.arange(len(known_items), dtype=np.float64)
        bw = 0.36
        k4 = [_to_float(_as_map(it.get("score_4w")).get("atlas_ood_ratio"), 0.0) or 0.0 for it in known_items]
        k5 = [_to_float(_as_map(it.get("score_5w")).get("atlas_ood_ratio"), 0.0) or 0.0 for it in known_items]
        lbl_seen: Counter[str] = Counter()
        klbl: list[str] = []
        for it in known_items:
            raw_lbl = str(it.get("label", "?"))
            idx_in_lbl = lbl_seen[raw_lbl]
            lbl_seen[raw_lbl] += 1
            wid = str(it.get("world_id", ""))
            for pref in (f"{raw_lbl}_add_", f"{raw_lbl}_"):
                if wid.startswith(pref):
                    wid = wid[len(pref) :]
                    break
            wid_short = wid[:11] if wid else f"id{idx_in_lbl}"
            klbl.append(f"{raw_lbl[:3]} HO{idx_in_lbl}\n{wid_short}")
        ax_kh.bar(kx - bw / 2, k4, width=bw, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.5, label="4W Atlas")
        ax_kh.bar(kx + bw / 2, k5, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="5W Atlas")
        ax_kh.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        for i in range(len(known_items)):
            dr = _to_float(known_items[i].get("atlas_ood_ratio_drift"), 0.0) or 0.0
            ax_kh.text(i, max(k4[i], k5[i]) + 0.03, f"Δ={_fmt_num(dr, 3)}", ha="center", va="bottom", fontsize=6.9)
        in4 = _fmt(kh_meta.get("known_in_atlas_4w"), 0)
        in5 = _fmt(kh_meta.get("known_in_atlas_5w"), 0)
        nt = _fmt(kh_meta.get("n_graphs"), 0)
        mx_dr = _fmt_num(kh_meta.get("max_atlas_ood_ratio_drift"), 4)
        ax_kh.text(
            0.03,
            0.96,
            f"Retained: {in4}/{nt} → {in5}/{nt} | max Δ={mx_dr}",
            transform=ax_kh.transAxes,
            ha="left",
            va="top",
            fontsize=7.9,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdf4", "edgecolor": "#86efac"},
        )
        ax_kh.set_ylim(0.0, max(1.22, max(k4 + k5, default=0.9) + 0.25))
        ax_kh.set_xticks(kx)
        ax_kh.set_xticklabels(klbl, fontsize=7.5)
        ax_kh.set_ylabel("Atlas OOD Ratio", fontsize=9.1, fontweight="bold")
        ax_kh.set_title("(D) Known 3W Holdout: 4W vs 5W Ratio Drift", fontsize=10.8, fontweight="bold", pad=9)
        ax_kh.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_kh.spines["top"].set_visible(False)
        ax_kh.spines["right"].set_visible(False)
        ax_kh.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: DFA Contrast, Broken Noise 5W Audit, Latency & Gate Telemetry
# ---------------------------------------------------------------------------


def plot_dfa_contrast_and_broken_noise_audit(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 2x2 DFA contrasts, broken noise 5W z-scores, Axis 1/2 latency speedup, and gate summary."""
    out = _ensure_parent(output_path)
    sec2 = _as_map(summary.get("section2_depth_phase_transition"))
    sec3 = _as_map(summary.get("section3_4w_to_5w_closure"))
    gates = _as_map(summary.get("gates"))
    runtime = _as_map(summary.get("runtime"))
    resume = _as_map(summary.get("resume_audit"))

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(hspace=0.42, wspace=0.32)
    ax_dfa, ax_bn, ax_lat, ax_gt = axes.ravel()
    title = "Cross-Automaton DFA Contrasts, Broken Noise 5W Audit, Latency & Gate Summary"

    # ---- Panel (A): DFA Contrasts GT vs Consensus (4W -> 5W) ----
    dfa_map = _as_map(sec3.get("dfa_contrasts"))
    if not dfa_map:
        _draw_placeholder(ax_dfa, "(A) Cross-Automaton DFA Contrasts", "No dfa_contrasts data available")
    else:
        d_keys = sorted(dfa_map.keys())
        labels, v4w, v5w, cl_tags = [], [], [], []
        for dk in d_keys:
            dm = _as_map(dfa_map.get(dk))
            short_d = _short_world(dk)
            for tag, k4, k5 in (("GT", "gt_4w", "gt_5w"), ("Cons", "consensus_4w", "consensus_5w")):
                s4, s5 = _as_map(dm.get(k4)), _as_map(dm.get(k5))
                labels.append(f"{short_d}\n({tag})")
                v4w.append(_to_float(s4.get("atlas_ood_ratio"), 0.0) or 0.0)
                v5w.append(_to_float(s5.get("atlas_ood_ratio"), 0.0) or 0.0)
                cl_tags.append(f"{_short_cluster(s4.get('closest_cluster'))}→{_short_cluster(s5.get('closest_cluster'))}")
        dx = np.arange(len(labels), dtype=np.float64)
        bw = 0.36
        b4 = ax_dfa.bar(dx - bw / 2, v4w, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.55, label="4W Atlas")
        b5 = ax_dfa.bar(dx + bw / 2, v5w, width=bw, color=_OI_PURPLE, edgecolor="#0f172a", linewidth=0.55, label="5W Atlas")
        ax_dfa.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="OOD boundary = 1.0")
        for bar, v in zip(list(b4) + list(b5), v4w + v5w):
            ax_dfa.text(bar.get_x() + bar.get_width() / 2, v + 0.025, _fmt_num(v, 2), ha="center", va="bottom", fontsize=7.3)
        for i, ct in enumerate(cl_tags):
            ax_dfa.text(i, max(v4w[i], v5w[i]) + 0.12, ct, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#334155")
        ax_dfa.set_ylim(0.0, max(1.95, max(v4w + v5w, default=1.5) + 0.32))
        ax_dfa.set_xticks(dx)
        ax_dfa.set_xticklabels(labels, fontsize=8.1, fontweight="bold")
        ax_dfa.set_ylabel("Atlas OOD Ratio", fontsize=9.1, fontweight="bold")
        ax_dfa.set_title("(A) DFA Contrasts: GT vs Consensus (4W → 5W)", fontsize=10.8, fontweight="bold", pad=9)
        ax_dfa.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_dfa.spines["top"].set_visible(False)
        ax_dfa.spines["right"].set_visible(False)
        ax_dfa.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

    # ---- Panel (B): Broken Noise 5W struct_z_score Distribution ----
    bn = _as_map(sec3.get("broken_noise_5w"))
    bn_items = [_as_map(x) for x in _as_list(bn.get("items"))]
    if not bn_items:
        _draw_placeholder(ax_bn, "(B) Broken Noise 5W Audit", "No broken_noise_5w items available")
    else:
        bn_sorted = sorted(
            bn_items,
            key=lambda it: _to_float(_as_map(it.get("score_5w")).get("struct_z_score"), 0.0) or 0.0,
        )
        bx = np.arange(len(bn_sorted), dtype=np.float64)
        bz = [_to_float(_as_map(it.get("score_5w")).get("struct_z_score"), 0.0) or 0.0 for it in bn_sorted]
        is_leak = [
            str(_as_map(it.get("score_5w")).get("quadrant", "")) != "broken_noise"
            for it in bn_sorted
        ]
        modes = [str(it.get("rewire_mode", "")) for it in bn_sorted]
        ax_bn.set_yscale("symlog", linthresh=3.0)
        for i, (z_val, lk, md) in enumerate(zip(bz, is_leak, modes)):
            col = _OI_VERMILION if lk else (_OI_BLUE if md == "degree_preserving" else _OI_GREEN)
            mk = "*" if lk else ("o" if md == "degree_preserving" else "s")
            sz = 150 if lk else 36
            ax_bn.scatter([i], [z_val], color=col, marker=mk, s=sz, edgecolor="#0f172a", linewidth=0.55, zorder=5 if lk else 4)
            if lk:
                tag_lbl = str(bn_sorted[i].get("tag", "?"))
                ax_bn.annotate(
                    f"{tag_lbl}\n(z={_fmt_num(z_val, 2)})",
                    xy=(i, z_val),
                    xytext=(max(0, i - 18), z_val * 0.48 if z_val > 10 else z_val + 4.0),
                    fontsize=7.0,
                    fontweight="bold",
                    color="#991b1b",
                    arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
                )
        ax_bn.axhline(3.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Struct z threshold = 3.0")
        n_q = _fmt(bn.get("n_quadrant_broken_noise"), 0)
        n_t = _fmt(bn.get("n_total"), 0)
        ax_bn.set_title(f"(B) Broken Noise 5W Struct Z ({n_q}/{n_t} rejected)", fontsize=10.8, fontweight="bold", pad=9)
        ax_bn.set_xlabel("Sorted Broken Noise Control Index", fontsize=9.1, fontweight="bold")
        ax_bn.set_ylabel("struct_z_score (symlog)", fontsize=9.1, fontweight="bold")
        ax_bn.grid(True, linestyle="--", alpha=0.32)
        ax_bn.spines["top"].set_visible(False)
        ax_bn.spines["right"].set_visible(False)
        leg_bn = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=_OI_BLUE, markeredgecolor="#0f172a", markersize=6, label="degree_preserving (rej)"),
            plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=_OI_GREEN, markeredgecolor="#0f172a", markersize=6, label="erdos_renyi (rej)"),
        ]
        if any(is_leak):
            leg_bn.append(plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=_OI_VERMILION, markeredgecolor="#0f172a", markersize=10, label="leak (not broken_noise)"))
        hb, lb = ax_bn.get_legend_handles_labels()
        ax_bn.legend(leg_bn + hb, [h.get_label() for h in leg_bn] + lb, loc="upper left", fontsize=7.2, frameon=True, facecolor="white")

    # ---- Panel (C): Axis 1 vs Axis 2 Speedup Ratio by Group ----
    groups: list[tuple[str, list[Mapping[str, Any]]]] = []
    s2_rows = [_as_map(r) for r in _as_list(sec2.get("rows"))]
    if s2_rows:
        groups.append(("Ladder GT\n(4W/5W)", [_as_map(r.get("gt_4w")) for r in s2_rows] + [_as_map(r.get("gt_5w")) for r in s2_rows]))
        groups.append(("Ladder Cons\n(4W/5W)", [_as_map(r.get("consensus_4w")) for r in s2_rows] + [_as_map(r.get("consensus_5w")) for r in s2_rows]))
    ho_scores = [
        _as_map(_as_map(v).get("score_4w"))
        for v in list(_as_map(sec3.get("unseen_deep_dyck_holdouts")).values())
        + list(_as_map(sec3.get("unseen_shallow_dyck_holdout")).values())
    ]
    if ho_scores:
        groups.append(("Holdouts\n(4W)", ho_scores))
    kh_scores = [_as_map(it.get("score_4w")) for it in _as_list(_as_map(sec3.get("known_3w_holdout_zero_drift")).get("items"))]
    if kh_scores:
        groups.append(("Known 3W\n(4W)", kh_scores))
    dfa_scores = [_as_map(_as_map(v).get("consensus_4w")) for v in dfa_map.values()]
    if dfa_scores:
        groups.append(("DFA Cons\n(4W)", dfa_scores))
    if bn_items:
        groups.append(("Broken Noise\n(5W)", [_as_map(it.get("score_5w")) for it in bn_items]))

    lat_sum = _as_map(sec3.get("latency_summary"))
    g_names, g_means, g_mins = [], [], []
    for gl, sc_list in groups:
        sp_vals = [_to_float(sc.get("speedup_ratio")) for sc in sc_list]
        sp_ok = [v for v in sp_vals if v is not None]
        if sp_ok:
            g_names.append(gl)
            g_means.append(float(np.mean(sp_ok)))
            g_mins.append(float(np.min(sp_ok)))

    if not g_names:
        _draw_placeholder(ax_lat, "(C) Axis 1 vs Axis 2 Speedup Ratio", "No latency telemetry available")
    else:
        lx = np.arange(len(g_names), dtype=np.float64)
        bars = ax_lat.bar(lx, g_means, width=0.58, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.55, label="Group Mean Speedup")
        ax_lat.scatter(lx, g_mins, color=_OI_ORANGE, marker="D", s=42, edgecolor="#0f172a", linewidth=0.6, zorder=5, label="Group Min Speedup")
        ax_lat.axhline(10.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Target 10.0x")
        for bar, mv in zip(bars, g_means):
            ax_lat.text(bar.get_x() + bar.get_width() / 2, mv + 0.8, f"{_fmt_num(mv, 1)}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ov_mean = _fmt_num(lat_sum.get("mean_axis1_speedup_ratio"), 2)
        ov_min = _fmt_num(lat_sum.get("min_axis1_speedup_ratio"), 2)
        n_ev = _fmt(lat_sum.get("n_evaluations"), 0)
        ax_lat.set_ylim(0.0, max(60.0, max(g_means) * 1.38))
        ax_lat.set_xticks(lx)
        ax_lat.set_xticklabels(g_names, fontsize=7.8)
        ax_lat.set_ylabel("Axis 1 Speedup Ratio (x)", fontsize=9.1, fontweight="bold")
        ax_lat.set_title(
            f"(C) Axis 1 Speedup (mean={ov_mean}x, min={ov_min}x, n={n_ev})",
            fontsize=10.4,
            fontweight="bold",
            pad=9,
        )
        ax_lat.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_lat.spines["top"].set_visible(False)
        ax_lat.spines["right"].set_visible(False)
        ax_lat.legend(loc="upper center", ncol=3, fontsize=7.4, frameon=True, facecolor="white")

    # ---- Panel (D): Gate Status Summary & Runtime Telemetry ----
    ax_gt.axis("off")
    ax_gt.set_title("(D) Gate Verdict (R2W5B-G1..G5) & Runtime Telemetry", fontsize=10.8, fontweight="bold", pad=9)
    y_cur = 0.90
    for gk in _GATE_ORDER:
        st = _gate_status(gates.get(gk))
        bg = "#dcfce7" if st == "PASS" else ("#fee2e2" if st == "FAIL" else "#e2e8f0")
        fg = "#166534" if st == "PASS" else ("#991b1b" if st == "FAIL" else "#334155")
        ax_gt.text(0.06, y_cur, gk, transform=ax_gt.transAxes, fontsize=10.2, fontweight="bold", va="center", color=_OI_DARK)
        ax_gt.text(
            0.34,
            y_cur,
            st,
            transform=ax_gt.transAxes,
            fontsize=9.5,
            fontweight="bold",
            va="center",
            ha="center",
            color=fg,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": bg, "edgecolor": fg, "linewidth": 0.9},
        )
        y_cur -= 0.125

    tel_lines = [
        f"Schema:   {summary.get('schema_version', 'legacy/minimal')}",
        f"Device:   {runtime.get('device', 'N/A')} (amp={runtime.get('amp_dtype', 'N/A')})",
        f"BF16:     enabled={runtime.get('amp_enabled', 'N/A')} | eval_fp32={runtime.get('bf16_eval_fp32', 'N/A')}",
        f"Elapsed:  {_fmt_num(summary.get('total_elapsed_sec'), 1)} s",
        f"Resume:   trained={resume.get('n_trained', 'N/A')} | resumed={resume.get('n_resumed', 'N/A')}",
    ]
    ax_gt.text(
        0.06,
        0.05,
        "\n".join(tel_lines),
        transform=ax_gt.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Standalone Base64 HTML Report
# ---------------------------------------------------------------------------


def render_dyck_ood_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
) -> Path:
    """Render a standalone single-file HTML report with 4 base64-embedded PNGs."""
    out = _ensure_parent(output_path)
    gates = _as_map(summary.get("gates"))
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    sec2 = _as_map(summary.get("section2_depth_phase_transition"))
    sec3 = _as_map(summary.get("section3_4w_to_5w_closure"))
    runtime = _as_map(summary.get("runtime"))
    resume = _as_map(summary.get("resume_audit"))

    # 1. Gate cards
    gate_cards: list[str] = []
    for gk in _GATE_ORDER:
        g_entry = gates.get(gk)
        st = _gate_status(g_entry)
        det = _as_map(g_entry)
        det_pairs = [
            f"{html.escape(str(k))}={_fmt(v, 4)}"
            for k, v in det.items()
            if k not in ("status", "quick_mode") and not isinstance(v, (dict, list))
        ]
        gate_cards.append(
            f'<div class="gate-card">'
            f'<div class="gate-head"><strong>{gk}</strong> {_status_badge(st)}</div>'
            f'<div class="gate-det">{"; ".join(det_pairs[:6]) or "—"}</div>'
            f'</div>'
        )

    # 2. Dynamic caveats banner
    caveats = _build_dynamic_caveats(summary)
    caveat_html = ""
    if caveats:
        items_li = "".join(
            f"<li><strong>{html.escape(head)}:</strong> {body}</li>"
            for head, body in caveats
        )
        caveat_html = (
            '<section class="card warn-card">'
            "<h2>Conditional Audit Notices (Dynamically Triggered)</h2>"
            f'<ul class="caveats">{items_li}</ul></section>'
        )

    # 3. Depth Phase Transition Table
    s2_rows_html: list[str] = []
    for r_raw in sorted(_as_list(sec2.get("rows")), key=lambda r: _to_float(_as_map(r).get("max_depth"), 0.0) or 0.0):
        r = _as_map(r_raw)
        gt4, cs4, cs5 = _as_map(r.get("gt_4w")), _as_map(r.get("consensus_4w")), _as_map(r.get("consensus_5w"))
        s2_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(r.get('world_key', 'N/A')))}</code></td>"
            f"<td>{_fmt(r.get('max_depth'), 0)}</td>"
            f"<td>{_fmt(r.get('n_types'), 0)}</td>"
            f"<td>{_fmt(r.get('n_states'), 0)}</td>"
            f"<td>{_fmt(gt4.get('atlas_ood_ratio'), 4)} ({html.escape(str(gt4.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(cs4.get('atlas_ood_ratio'), 4)} ({html.escape(str(cs4.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(cs4.get('local_block_ood_ratio'), 4)} / {_fmt(cs4.get('geodesic_block_ood_ratio'), 4)}</td>"
            f"<td>{_fmt(cs5.get('atlas_ood_ratio'), 4)} ({html.escape(str(cs5.get('closest_cluster', 'N/A')))})</td>"
            "</tr>"
        )
    s2_rho_txt = (
        f"Spearman ρ (4W): GT atlas={_fmt(sec2.get('spearman_rho_gt_atlas_4w'), 4)}, "
        f"Consensus atlas={_fmt(sec2.get('spearman_rho_consensus_atlas_4w'), 4)}, "
        f"Consensus geo={_fmt(sec2.get('spearman_rho_consensus_geo_4w'), 4)}"
    )

    # 4. 4W -> 5W Closure Table
    fc_rows_html: list[str] = []
    for grp_name, mapping_key in (
        ("Deep HO", "unseen_deep_dyck_holdouts"),
        ("Shallow HO", "unseen_shallow_dyck_holdout"),
    ):
        for hk, hv in sorted(_as_map(sec3.get(mapping_key)).items()):
            hm = _as_map(hv)
            s4, s5 = _as_map(hm.get("score_4w")), _as_map(hm.get("score_5w"))
            fc_rows_html.append(
                "<tr>"
                f"<td>{grp_name}</td>"
                f"<td><code>{html.escape(str(hk))}</code></td>"
                f"<td>{_fmt(s4.get('atlas_ood_ratio'), 4)} ({html.escape(str(s4.get('closest_cluster', 'N/A')))}, {html.escape(str(s4.get('quadrant', 'N/A')))})</td>"
                f"<td>{_fmt(s5.get('atlas_ood_ratio'), 4)} ({html.escape(str(s5.get('closest_cluster', 'N/A')))}, {html.escape(str(s5.get('quadrant', 'N/A')))})</td>"
                f"<td>{_fmt(s4.get('struct_z_score'), 2)}</td>"
                "</tr>"
            )
    kh_meta = _as_map(sec3.get("known_3w_holdout_zero_drift"))
    if kh_meta:
        fc_rows_html.append(
            "<tr>"
            "<td>Known 3W</td>"
            "<td><code>known_3w_holdout</code></td>"
            f"<td>{_fmt(kh_meta.get('known_in_atlas_4w'), 0)}/{_fmt(kh_meta.get('n_graphs'), 0)} known</td>"
            f"<td>{_fmt(kh_meta.get('known_in_atlas_5w'), 0)}/{_fmt(kh_meta.get('n_graphs'), 0)} known</td>"
            f"<td>max Δ={_fmt(kh_meta.get('max_atlas_ood_ratio_drift'), 4)}</td>"
            "</tr>"
        )

    # 5. DFA Contrast & Broken Noise Outliers Table
    dfa_rows_html: list[str] = []
    for dk, dv in sorted(_as_map(sec3.get("dfa_contrasts")).items()):
        dm = _as_map(dv)
        g4, g5 = _as_map(dm.get("gt_4w")), _as_map(dm.get("gt_5w"))
        c4, c5 = _as_map(dm.get("consensus_4w")), _as_map(dm.get("consensus_5w"))
        dfa_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(dk))}</code></td>"
            f"<td>{_fmt(g4.get('atlas_ood_ratio'), 4)} ({html.escape(str(g4.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(g5.get('atlas_ood_ratio'), 4)} ({html.escape(str(g5.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(c4.get('atlas_ood_ratio'), 4)} ({html.escape(str(c4.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(c5.get('atlas_ood_ratio'), 4)} ({html.escape(str(c5.get('closest_cluster', 'N/A')))}, {html.escape(str(c5.get('quadrant', 'N/A')))})</td>"
            "</tr>"
        )

    bn = _as_map(sec3.get("broken_noise_5w"))
    bn_leaks = [
        _as_map(it)
        for it in _as_list(bn.get("items"))
        if str(_as_map(_as_map(it).get("score_5w")).get("quadrant", "")) != "broken_noise"
    ]
    bn_leak_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(str(it.get('tag', 'N/A')))}</code></td>"
        f"<td>{html.escape(str(it.get('rewire_mode', 'N/A')))}</td>"
        f"<td>{_fmt(_as_map(it.get('score_5w')).get('atlas_ood_ratio'), 4)}</td>"
        f"<td>{_fmt(_as_map(it.get('score_5w')).get('struct_z_score'), 2)}</td>"
        f"<td>{html.escape(str(_as_map(it.get('score_5w')).get('quadrant', 'N/A')))}</td>"
        "</tr>"
        for it in bn_leaks
    )
    bn_summary_str = (
        f"Broken Noise 5W rejection: {_fmt(bn.get('n_quadrant_broken_noise'), 0)}/{_fmt(bn.get('n_total'), 0)} "
        f"(unstructured={_fmt(bn.get('n_unstructured'), 0)}/{_fmt(bn.get('n_total'), 0)})"
    )

    # 6. Full 20-World Table
    w_rows_html: list[str] = []
    for wk, wd in _sorted_worlds(sec1):
        bodies = _as_map(wd.get("bodies"))
        cg = _as_map(wd.get("consensus_ghost"))
        st = _as_map(cg.get("stats"))
        w_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(wk)}</code></td>"
            f"<td>{html.escape(str(wd.get('role', 'N/A')))}</td>"
            f"<td>{_fmt(_as_map(_as_map(bodies.get('transformer')).get('eval_metrics')).get('exact_match_acc'), 4)}</td>"
            f"<td>{_fmt(_as_map(_as_map(bodies.get('gru')).get('eval_metrics')).get('exact_match_acc'), 4)}</td>"
            f"<td>{_fmt(_as_map(_as_map(bodies.get('pair_cnn')).get('eval_metrics')).get('exact_match_acc'), 4)}</td>"
            f"<td>{_fmt(cg.get('calibrated_alignment'), 4)}</td>"
            f"<td>{_fmt(cg.get('f1'), 4)}</td>"
            f"<td>{_fmt(wd.get('max_raw_view_calibrated_alignment'), 4)}</td>"
            f"<td>{_fmt(_as_map(wd.get('rewired_nulls')).get('max_null_calibrated_alignment'), 4)}</td>"
            f"<td>{_fmt(st.get('mean_degree'), 2)}</td>"
            f"<td>{_fmt(st.get('lcc_ratio'), 2)}</td>"
            "</tr>"
        )

    # 7. Embed 4 PNG figures
    fig_order = [
        ("01_dyck_bodies_and_consensus", "Figure 1 — Dyck-k / DFA 3-Body Performance, Consensus Alignment & Graph Health"),
        ("02_depth_phase_transition_and_sensitivity", "Figure 2 — Depth Phase Transition (D=4..8) & min_agreement Sensitivity"),
        ("03_four_to_five_world_fault_closure", "Figure 3 — 4W → 5W Atlas Expansion, Fault Closure & Zero-Drift Audit"),
        ("04_dfa_contrast_and_broken_noise_audit", "Figure 4 — DFA Contrasts, Broken Noise 5W Audit & Latency Telemetry"),
    ]
    fig_blocks: list[str] = []
    for key, cap in fig_order:
        p = Path(figure_paths[key])
        b64 = _encode_png_base64(p)
        fig_blocks.append(
            f'<section class="card"><h2>{html.escape(cap)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}" /></section>'
        )

    lat_sum = _as_map(sec3.get("latency_summary"))
    schema_ver = html.escape(str(summary.get("schema_version", "legacy/minimal")))
    created_at = html.escape(str(summary.get("created_at", "N/A")))
    elapsed = _fmt(summary.get("total_elapsed_sec"), 1)
    device_s = html.escape(str(runtime.get("device", "N/A")))
    amp_s = html.escape(str(runtime.get("amp_dtype", "N/A")))
    sp_mean = _fmt(lat_sum.get("mean_axis1_speedup_ratio"), 2)
    sp_min = _fmt(lat_sum.get("min_axis1_speedup_ratio"), 2)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — R2W5 World #5 (Dyck-k / DFA) OOD Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; line-height: 1.45; }}
  .wrap {{ max-width: 1460px; margin: 0 auto; padding: 24px; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #cbd5e1; font-size: 13px; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.05); }}
  .warn-card {{ background: #fff7ed; border-color: #fdba74; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .gate-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }}
  .gate-card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; }}
  .gate-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .gate-det {{ font-size: 11px; color: #475569; font-family: ui-monospace, SFMono-Regular, monospace; word-break: break-word; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 1000px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #fcfdff; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .badge.info {{ background: #e0f2fe; color: #075985; }}
  .muted {{ color: #475569; font-size: 12px; margin: 0 0 8px 0; }}
  .table-wrap {{ overflow-x: auto; }}
  img {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
  ul.caveats {{ margin: 6px 0 0 0; padding-left: 20px; font-size: 13px; }}
  ul.caveats li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — World #5 (Dyck-k / DFA) OOD &amp; 4W→5W Fault Closure Report</h1>
    <div class="meta">Schema: {schema_ver} | Created: {created_at} | Device: {device_s} ({amp_s}) | Elapsed: {elapsed} s | Trained/Resumed: {_fmt(resume.get('n_trained'), 0)}/{_fmt(resume.get('n_resumed'), 0)} | Axis 1 Speedup: mean {sp_mean}x (min {sp_min}x)</div>
  </header>

  <section class="card">
    <h2>Gate Summary (R2W5B-G1..R2W5B-G5)</h2>
    <div class="gate-grid">{"".join(gate_cards)}</div>
  </section>

  {caveat_html}

  {"".join(fig_blocks)}

  <div class="grid-2">
    <section class="card">
      <h2>Depth Phase Transition Ladder (4W → 5W)</h2>
      <p class="muted">{html.escape(s2_rho_txt)}</p>
      <div class="table-wrap"><table>
        <thead><tr><th>World</th><th>D</th><th>K</th><th>States</th><th>GT 4W</th><th>Cons 4W</th><th>Loc / Geo 4W</th><th>Cons 5W</th></tr></thead>
        <tbody>{"".join(s2_rows_html) or '<tr><td colspan="8">Depth phase transition entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>

    <section class="card">
      <h2>4W → 5W Fault Closure &amp; Zero-Drift</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Group</th><th>Target</th><th>4W Atlas</th><th>5W Atlas</th><th>Struct Z / Drift</th></tr></thead>
        <tbody>{"".join(fc_rows_html) or '<tr><td colspan="5">Closure entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>Cross-Automaton DFA Contrasts</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>World</th><th>GT 4W</th><th>GT 5W</th><th>Cons 4W</th><th>Cons 5W</th></tr></thead>
        <tbody>{"".join(dfa_rows_html) or '<tr><td colspan="5">DFA contrast entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>

    <section class="card">
      <h2>Broken Noise 5W Audit</h2>
      <p class="muted">{html.escape(bn_summary_str)}</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Leak Tag</th><th>Mode</th><th>5W OOD Ratio</th><th>Struct Z</th><th>Quadrant</th></tr></thead>
        <tbody>{bn_leak_rows or '<tr><td colspan="5">No broken noise rejection leaks.</td></tr>'}</tbody>
      </table></div>
    </section>
  </div>

  <section class="card">
    <h2>All Worlds &amp; 3-Body Consensus Summary</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>World Key</th><th>Role</th><th>Trans EM</th><th>GRU EM</th><th>PairCNN EM</th><th>Cons Cal</th><th>Cons F1</th><th>max(Raw)</th><th>max(Null)</th><th>Mean Deg</th><th>LCC</th></tr></thead>
      <tbody>{"".join(w_rows_html) or '<tr><td colspan="11">World entries unavailable.</td></tr>'}</tbody>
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


def render_all_dyck_ood_artifacts(
    summary: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate all 4 PNG figures and the single-file base64 HTML report in ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_paths = {
        "01_dyck_bodies_and_consensus": plot_dyck_bodies_and_consensus(
            summary, out_dir / "01_dyck_bodies_and_consensus.png"
        ),
        "02_depth_phase_transition_and_sensitivity": plot_depth_phase_transition_and_sensitivity(
            summary, out_dir / "02_depth_phase_transition_and_sensitivity.png"
        ),
        "03_four_to_five_world_fault_closure": plot_four_to_five_world_fault_closure(
            summary, out_dir / "03_four_to_five_world_fault_closure.png"
        ),
        "04_dfa_contrast_and_broken_noise_audit": plot_dfa_contrast_and_broken_noise_audit(
            summary, out_dir / "04_dfa_contrast_and_broken_noise_audit.png"
        ),
    }
    report_path = render_dyck_ood_html_report(summary, fig_paths, out_dir / "report.html")
    return {**fig_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and report.html from an existing exp11 summary.json (read-only)."
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (this CLI is always read-only).",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("artifacts/exp11_dyck_ood/summary.json"),
        help="Path to existing summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp11_dyck_ood"),
        help="Directory to write 4 PNGs and report.html.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    if not args.summary.is_file():
        raise FileNotFoundError(f"summary.json not found: {args.summary}")
    summary_payload = json.loads(args.summary.read_text(encoding="utf-8"))
    rendered = render_all_dyck_ood_artifacts(summary_payload, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
