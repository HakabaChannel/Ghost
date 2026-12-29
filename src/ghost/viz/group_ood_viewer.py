"""Batch W6-C World #6 Non-Abelian Finite Group OOD & Dual-Track Viewer (P-6 compliant).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both full ``exp15_group_ood_and_exec_v1`` summaries and minimal/legacy payloads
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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

_ROLE_ORDER: tuple[str, ...] = ("corpus", "holdout", "ladder", "contrast")
_ROLE_LABELS: dict[str, str] = {
    "corpus": "Corpus",
    "holdout": "Holdout",
    "ladder": "Ladder",
    "contrast": "Contrast",
}
_ROLE_COLORS: dict[str, str] = {
    "corpus": _OI_BLUE,
    "holdout": _OI_GREEN,
    "ladder": _OI_ORANGE,
    "contrast": _OI_PURPLE,
}
_BODY_ORDER: tuple[str, ...] = ("transformer", "gru", "pair_cnn")
_BODY_DISPLAY: dict[str, str] = {
    "transformer": "Transformer",
    "gru": "GRU",
    "pair_cnn": "PairCNN",
}
_BODY_COLORS: dict[str, str] = {
    "transformer": _OI_BLUE,
    "gru": _OI_GREEN,
    "pair_cnn": _OI_ORANGE,
}
_BODY_MARKERS: dict[str, str] = {
    "transformer": "o",
    "gru": "s",
    "pair_cnn": "D",
}
_GATE_ORDER: tuple[str, ...] = ("W6B-G1", "W6B-G2", "W6B-G3", "W6B-G4", "W6B-G5")
_DEFAULT_SUMMARY_PATH = Path("artifacts/exp15_group_ood/summary.json")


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
    if not math.isfinite(fv):
        return default
    return _normalize_zero(fv, 8)


def _to_raw_float(val: Any, default: float | None = None) -> float | None:
    """Parse finite float without snapping tiny positive values (e.g. 1e-13) to zero."""
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _fmt_sci_or_num(val: Any, digits: int = 4, none_str: str = "N/A") -> str:
    """Format finite float, preserving tiny nonzero magnitudes in scientific notation.

    Strictly prevents signed zero (``-0.000``) while avoiding rounding small
    positive values like ``7.68e-13`` down to ``0.0000``.
    """
    fv = _to_raw_float(val)
    if fv is None:
        return none_str
    if fv == 0.0:
        return f"{0.0:.{digits}f}"
    abs_v = abs(fv)
    if abs_v < 1e-3 and fv > 0.0:
        return f"{fv:.2e}"
    if abs_v >= 1e5:
        return f"{fv:.2e}"
    nv = _normalize_zero(fv, digits)
    if nv == 0.0:
        return f"{0.0:.{digits}f}"
    return f"{nv:.{digits}f}"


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
    if s == "PARTIAL":
        return f'<span class="badge partial">{esc}</span>'
    if s == "FAIL":
        return f'<span class="badge fail">{esc}</span>'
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


def _style_axis(ax: Any, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.35, zorder=0)


def _sorted_worlds(sec1: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    role_idx = {r: i for i, r in enumerate(_ROLE_ORDER)}
    items = [(str(k), _as_map(v)) for k, v in sec1.items() if isinstance(v, Mapping)]
    items.sort(key=lambda kv: (role_idx.get(str(kv[1].get("role", "")), 99), kv[0]))
    return items


def _short_world(name: str) -> str:
    return (
        name.replace("contrast_symmetric_", "c:sym_")
        .replace("contrast_", "c:")
        .replace("holdout_", "HO:")
        .replace("ladder_", "lad:")
    )


def _short_family(name: str) -> str:
    return (
        name.replace("abelian_prism_", "abelian_")
        .replace("dihedral_", "D_")
        .replace("symmetric_", "sym_")
    )


def _load_summary(path: str | Path) -> dict[str, Any]:
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {in_path}")
    parsed = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {in_path}, got {type(parsed).__name__}.")
    return parsed


def _build_dynamic_notes(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Build dynamic scientific boundary notes strictly from live ``summary`` values."""
    notes: list[tuple[str, str]] = []
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    worlds = _sorted_worlds(sec1)

    # 1. Worlds where any body eval_acc < 0.40
    low_acc_entries: list[str] = []
    for wk, wd in worlds:
        bodies = _as_map(wd.get("bodies"))
        for bk in _BODY_ORDER:
            acc = _to_raw_float(_as_map(bodies.get(bk)).get("eval_acc"))
            if acc is not None and acc < 0.40:
                low_acc_entries.append(f"{html.escape(wk)}/{bk}={_fmt_num(acc, 4)}")
    if low_acc_entries:
        notes.append(
            (
                "Low Body Accuracy Below 0.40 Gate Line",
                f"Detected {len(low_acc_entries)} body run(s) with eval_acc &lt; 0.40: "
                + ", ".join(low_acc_entries)
                + ".",
            )
        )

    # 2. Worlds where layer selection picked shallow early layers
    shallow_tags = {"block_1", "conv_1", "gru_1"}
    shallow_worlds: list[str] = []
    for wk, wd in worlds:
        sel = _as_map(wd.get("selected_layers"))
        picked = [str(v) for v in sel.values() if str(v) in shallow_tags]
        if picked:
            shallow_worlds.append(f"{html.escape(wk)} ({', '.join(html.escape(str(v)) for v in sel.values())})")
    if shallow_worlds:
        notes.append(
            (
                "Shallow Layer Selection Observed",
                f"{len(shallow_worlds)} world(s) selected at least one early layer (block_1/conv_1/gru_1): "
                + "; ".join(shallow_worlds)
                + ".",
            )
        )

    # 3. Worlds where consensus did not beat max raw or max null
    weak_cons: list[str] = []
    for wk, wd in worlds:
        c = _as_map(wd.get("consensus_060"))
        if not c:
            continue
        if c.get("beats_max_raw_cal") is False or c.get("beats_max_null_cal") is False:
            weak_cons.append(
                f"{html.escape(wk)} (cal={_fmt_num(c.get('gt_cal'), 4)}, "
                f"bRaw={c.get('beats_max_raw_cal')}, bNull={c.get('beats_max_null_cal')})"
            )
    if weak_cons:
        notes.append(
            (
                "Consensus Margin Below Raw/Null Baseline",
                f"{len(weak_cons)} world(s) did not exceed max(Raw) or max(Null) calibrated alignment: "
                + ", ".join(weak_cons)
                + ".",
            )
        )

    # 4. Non-group 6W assignment for non-corpus worlds
    unabsorbed_group: list[str] = []
    for wk, wd in worlds:
        role = str(wd.get("role", ""))
        if role == "corpus":
            continue
        o6 = _as_map(_as_map(wd.get("consensus_060")).get("ood_6w"))
        if o6 and str(o6.get("quadrant", "")) != "known_in_atlas":
            unabsorbed_group.append(
                f"{html.escape(wk)} [{html.escape(role)}] "
                f"(6W={_fmt_num(o6.get('atlas_ood_ratio'), 3)}, "
                f"closest={html.escape(str(o6.get('closest_cluster', 'N/A')))}, "
                f"q={html.escape(str(o6.get('quadrant', 'N/A')))})"
            )
    if unabsorbed_group:
        notes.append(
            (
                "Non-Corpus Worlds Remaining Outside 6W Known Atlas",
                f"{len(unabsorbed_group)} world(s) remained OOD under the 6W Atlas: "
                + "; ".join(unabsorbed_group)
                + ".",
            )
        )

    return notes


# ---------------------------------------------------------------------------
# Figure 1: World #6 Bodies & Unsupervised Consensus Ghost Quality
# ---------------------------------------------------------------------------


def plot_group_bodies_and_consensus(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 3-body eval_acc (left) and consensus_060 quality vs null/latent-only (right)."""
    out = _ensure_parent(output_path)
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    worlds = _sorted_worlds(sec1)

    n_w = len(worlds)
    fig_h = max(6.4, 0.42 * max(n_w, 6) + 2.4)
    fig, (ax_acc, ax_cal) = plt.subplots(
        1, 2, figsize=(17.2, fig_h), dpi=160, gridspec_kw={"width_ratios": [1.05, 1.32]}
    )
    fig.patch.set_facecolor("white")
    title = "World #6 (Non-Abelian Finite Groups) — 3-Body Accuracy & Consensus Ghost Audit"

    if not worlds:
        _draw_placeholder(ax_acc, "(A) 3-Body Eval Accuracy", "No section1_worlds_and_bodies data")
        _draw_placeholder(ax_cal, "(B) Consensus Ghost Quality (SEL@0.60)", "No section1_worlds_and_bodies data")
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    y_pos = np.arange(n_w, dtype=np.float64)
    labels = [f"{_short_world(wk)} [{str(wd.get('role', '?'))[:4]}]" for wk, wd in worlds]

    # ---- Left Panel: 3-Body eval_acc dumbbell / dot plot ----
    rand_accs: list[float] = []
    for i, (_, wd) in enumerate(worlds):
        bodies = _as_map(wd.get("bodies"))
        vals_i: list[float] = []
        for bk in _BODY_ORDER:
            bd = _as_map(bodies.get(bk))
            ev = _to_raw_float(bd.get("eval_acc"))
            ra = _to_raw_float(bd.get("random_eval_acc"))
            if ra is not None:
                rand_accs.append(ra)
            if ev is not None:
                vals_i.append(ev)
                ax_acc.scatter(
                    ev,
                    i,
                    color=_BODY_COLORS[bk],
                    marker=_BODY_MARKERS[bk],
                    s=54,
                    edgecolor="#0f172a",
                    linewidth=0.55,
                    zorder=5,
                )
        if len(vals_i) >= 2:
            ax_acc.plot([min(vals_i), max(vals_i)], [i, i], color="#cbd5e1", linewidth=2.0, zorder=3)

    # Role group separator lines
    for i in range(1, n_w):
        if str(worlds[i][1].get("role", "")) != str(worlds[i - 1][1].get("role", "")):
            ax_acc.axhline(i - 0.5, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=2)

    ax_acc.axvline(0.40, color=_OI_VERMILION, linestyle="--", linewidth=1.4, zorder=2)
    if rand_accs:
        mean_rand = float(np.mean(rand_accs))
        ax_acc.axvline(mean_rand, color=_OI_SLATE, linestyle="-.", linewidth=1.2, zorder=2)

    ax_acc.set_yticks(y_pos)
    ax_acc.set_yticklabels(labels, fontsize=8.0)
    ax_acc.invert_yaxis()
    ax_acc.set_xlim(-0.03, 1.06)
    ax_acc.set_xlabel("Evaluation Accuracy (eval_acc)", fontsize=9.8, fontweight="bold")
    ax_acc.set_title("(A) Heterogeneous 3-Body Accuracy by Role", fontsize=11.0, fontweight="bold", pad=10)
    _style_axis(ax_acc, grid_axis="x")

    leg_acc = [
        Line2D([0], [0], marker=_BODY_MARKERS[bk], color="w", label=_BODY_DISPLAY[bk],
               markerfacecolor=_BODY_COLORS[bk], markeredgecolor="#0f172a", markersize=7.5)
        for bk in _BODY_ORDER
    ]
    leg_acc.append(Line2D([0], [0], color=_OI_VERMILION, linestyle="--", linewidth=1.4, label="Gate line (0.40)"))
    if rand_accs:
        leg_acc.append(
            Line2D([0], [0], color=_OI_SLATE, linestyle="-.", linewidth=1.2,
                   label=f"Mean random ({_fmt_num(np.mean(rand_accs), 3)})")
        )
    ax_acc.legend(
        handles=leg_acc,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        fontsize=8.0,
        frameon=True,
        facecolor="white",
    )

    # ---- Right Panel: Consensus gt_cal bars + diagnostic latent-only + raw/null ----
    cons_cal: list[float] = []
    diag_cal: list[float | None] = []
    raw_cal: list[float | None] = []
    null_cal: list[float | None] = []
    role_cols: list[str] = []
    meta_texts: list[str] = []
    beat_raw_cnt = 0
    beat_null_cnt = 0

    for _, wd in worlds:
        c = _as_map(wd.get("consensus_060"))
        cv = _to_raw_float(c.get("gt_cal"), 0.0) or 0.0
        f1v = _to_raw_float(c.get("gt_f1"))
        st = _as_map(c.get("stats"))
        lcc = _to_raw_float(st.get("lcc_ratio"))
        deg = _to_raw_float(st.get("mean_degree"))
        dl = _as_map(wd.get("diagnostic_latent_only_060"))
        dv = _to_raw_float(dl.get("gt_cal"))
        rv = _to_raw_float(wd.get("max_raw_cal"))
        nv = _to_raw_float(_as_map(c.get("rewired_nulls")).get("max_null_cal"))

        if c.get("beats_max_raw_cal") is True:
            beat_raw_cnt += 1
        if c.get("beats_max_null_cal") is True:
            beat_null_cnt += 1

        cons_cal.append(cv)
        diag_cal.append(dv)
        raw_cal.append(rv)
        null_cal.append(nv)
        role_cols.append(_ROLE_COLORS.get(str(wd.get("role", "")), _OI_SLATE))
        meta_texts.append(
            f"F1={_fmt_num(f1v, 2)} | LCC={_fmt_num(lcc, 2)} | d={_fmt_num(deg, 1)}"
        )

    ax_cal.barh(y_pos, cons_cal, height=0.62, color=role_cols, edgecolor="#0f172a", linewidth=0.5, alpha=0.88, zorder=3)
    for i in range(n_w):
        if diag_cal[i] is not None:
            ax_cal.scatter(diag_cal[i], i, marker="D", s=34, color="white", edgecolor="#0f172a", linewidth=1.1, zorder=6)
        if raw_cal[i] is not None:
            ax_cal.scatter(raw_cal[i], i, marker="^", s=30, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.6, zorder=5)
        if null_cal[i] is not None:
            ax_cal.scatter(null_cal[i], i, marker="x", s=34, color=_OI_VERMILION, linewidth=1.4, zorder=6)

    for i in range(1, n_w):
        if str(worlds[i][1].get("role", "")) != str(worlds[i - 1][1].get("role", "")):
            ax_cal.axhline(i - 0.5, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=2)

    all_c_vals = cons_cal + [v for v in diag_cal if v is not None] + [v for v in raw_cal if v is not None] + [v for v in null_cal if v is not None]
    xmax_data = max(max(all_c_vals, default=0.3), 0.25)
    xmin_data = min(min(all_c_vals, default=0.0), -0.01)
    text_x = xmax_data + 0.018
    ax_cal.set_xlim(xmin_data - 0.015, xmax_data + max(0.16, xmax_data * 0.62))
    for i, mtxt in enumerate(meta_texts):
        ax_cal.text(text_x, i, mtxt, va="center", ha="left", fontsize=7.2, color=_OI_DARK, family="monospace")

    ax_cal.axvline(0.0, color=_OI_DARK, linewidth=0.9, zorder=2)
    ax_cal.set_yticks(y_pos)
    ax_cal.set_yticklabels(labels, fontsize=8.0)
    ax_cal.invert_yaxis()
    ax_cal.set_xlabel("Calibrated Alignment (gt_cal)", fontsize=9.8, fontweight="bold")
    ax_cal.set_title(
        f"(B) Consensus SEL@0.60 vs Latent/Raw/Null [Raw:{beat_raw_cnt}/{n_w}, Null:{beat_null_cnt}/{n_w}]",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    _style_axis(ax_cal, grid_axis="x")

    seen_roles = []
    for _, wd in worlds:
        r = str(wd.get("role", ""))
        if r in _ROLE_COLORS and r not in seen_roles:
            seen_roles.append(r)
    leg_cal: list[Any] = [
        Patch(facecolor=_ROLE_COLORS[r], edgecolor="#0f172a", linewidth=0.5, label=_ROLE_LABELS.get(r, r))
        for r in seen_roles
    ]
    leg_cal.extend([
        Line2D([0], [0], marker="D", color="w", label="DIAG latent@0.60", markerfacecolor="white", markeredgecolor="#0f172a", markersize=6.2),
        Line2D([0], [0], marker="^", color="w", label="max(Raw)", markerfacecolor=_OI_SKY, markeredgecolor="#0f172a", markersize=6.2),
        Line2D([0], [0], marker="x", color="w", label="max(Null)", markeredgecolor=_OI_VERMILION, markersize=6.5, markeredgewidth=1.4),
    ])
    ax_cal.legend(
        handles=leg_cal,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
    )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.17, wspace=0.34)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: 5W -> 6W Atlas Expansion & Fault Closure
# ---------------------------------------------------------------------------


def plot_five_to_six_world_fault_closure(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 2-axis OOD quadrant map (5W->6W shifts + BN) and unseen holdout closure bars."""
    out = _ensure_parent(output_path)
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    sec3 = _as_map(summary.get("section3_5w_to_6w_closure"))
    worlds = _sorted_worlds(sec1)

    fig, (ax_q, ax_bar) = plt.subplots(
        1, 2, figsize=(16.8, 7.6), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.05]}
    )
    fig.patch.set_facecolor("white")
    title = "5-World → 6-World Atlas Expansion, Fault Closure & Broken-Noise Rejection"

    # ---- Left Panel: 2-Axis Quadrant Map ----
    pts_5w: list[tuple[str, str, float, float]] = []
    pts_6w: list[tuple[str, str, float, float]] = []
    arrows: list[tuple[float, float, float, float, str]] = []
    for wk, wd in worlds:
        role = str(wd.get("role", "corpus"))
        c = _as_map(wd.get("consensus_060"))
        o5 = _as_map(c.get("ood_5w"))
        o6 = _as_map(c.get("ood_6w"))
        x5, y5 = _to_raw_float(o5.get("atlas_ood_ratio")), _to_raw_float(o5.get("struct_z_score"))
        x6, y6 = _to_raw_float(o6.get("atlas_ood_ratio")), _to_raw_float(o6.get("struct_z_score"))
        if x5 is not None and y5 is not None:
            pts_5w.append((wk, role, x5, y5))
        if x6 is not None and y6 is not None:
            pts_6w.append((wk, role, x6, y6))
        if x5 is not None and y5 is not None and x6 is not None and y6 is not None and abs(x6 - x5) > 1e-4:
            arrows.append((x5, y5, x6, y6, role))

    bn = _as_map(sec3.get("broken_noise_6w"))
    bn_items = [_as_map(it) for it in _as_list(bn.get("items"))]
    bn_xy = []
    for it in bn_items:
        bx = _to_raw_float(it.get("atlas_ood_ratio_6w"))
        by = _to_raw_float(it.get("struct_z_score_6w"))
        if bx is not None and by is not None:
            bn_xy.append((bx, by))

    all_x = [p[2] for p in pts_5w] + [p[2] for p in pts_6w] + [b[0] for b in bn_xy]
    all_y = [p[3] for p in pts_5w] + [p[3] for p in pts_6w] + [b[1] for b in bn_xy]

    if not all_x:
        _draw_placeholder(ax_q, "(A) 2-Axis OOD Quadrant Map (5W → 6W)", "No OOD score data available")
    else:
        ax_q.set_yscale("symlog", linthresh=2.0)
        for x5, y5, x6, y6, role in arrows:
            ax_q.annotate(
                "",
                xy=(x6, y6),
                xytext=(x5, y5),
                arrowprops={"arrowstyle": "->", "color": _ROLE_COLORS.get(role, _OI_SLATE), "alpha": 0.45, "lw": 1.2},
                zorder=2,
            )

        for role in _ROLE_ORDER:
            p5 = [p for p in pts_5w if p[1] == role]
            p6 = [p for p in pts_6w if p[1] == role]
            col = _ROLE_COLORS.get(role, _OI_SLATE)
            if p5:
                ax_q.scatter(
                    [p[2] for p in p5], [p[3] for p in p5],
                    s=58, facecolors="none", edgecolors=col, linewidths=1.4, marker="o",
                    label=f"{_ROLE_LABELS.get(role, role)} (5W)", zorder=4,
                )
            if p6:
                ax_q.scatter(
                    [p[2] for p in p6], [p[3] for p in p6],
                    s=64, c=col, edgecolors="#0f172a", linewidths=0.6, marker="o",
                    label=f"{_ROLE_LABELS.get(role, role)} (6W)", zorder=5,
                )
        if bn_xy:
            ax_q.scatter(
                [b[0] for b in bn_xy], [b[1] for b in bn_xy],
                s=34, c=_OI_VERMILION, marker="x", linewidths=1.25,
                label=f"6W Rewired Null ({len(bn_xy)})", zorder=4,
            )

        ax_q.axvline(1.0, color=_OI_VERMILION, linestyle="--", linewidth=1.4, zorder=2)
        ax_q.axhline(2.0, color=_OI_DARK, linestyle="--", linewidth=1.2, zorder=2)

        xmin = max(0.0, min(all_x) - 0.15)
        xmax = max(max(all_x) * 1.08, 3.3)
        ymin = min(min(all_y) - 0.6, -1.2)
        ymax = max(max(all_y) * 3.8, 55.0)
        ax_q.set_xlim(xmin, xmax)
        ax_q.set_ylim(ymin, ymax)

        ax_q.text(0.02, 0.96, "Known in Atlas\n(x ≤ 1, z > 2)", transform=ax_q.transAxes,
                  ha="left", va="top", fontsize=7.8, fontweight="bold", color="#065f46",
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ecfdf5", "edgecolor": "#a7f3d0"})
        ax_q.text(0.98, 0.96, "Unknown Frontier\n(x > 1, z > 2)", transform=ax_q.transAxes,
                  ha="right", va="top", fontsize=7.8, fontweight="bold", color="#9a3412",
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff7ed", "edgecolor": "#fdba74"})
        ax_q.text(0.02, 0.03, "Broken Noise\n(z ≤ 2)", transform=ax_q.transAxes,
                  ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#334155",
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"})

        ax_q.set_xlabel("Axis 1: Atlas OOD Ratio (boundary = 1.0)", fontsize=9.8, fontweight="bold")
        ax_q.set_ylabel("Axis 2: Struct Z-Score (symlog, boundary = 2.0)", fontsize=9.6, fontweight="bold")
        ax_q.set_title("(A) 2-Axis OOD Quadrant Map (5W Hollow → 6W Solid)", fontsize=10.8, fontweight="bold", pad=10)
        _style_axis(ax_q, grid_axis="both")
        ax_q.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=3,
            fontsize=7.6,
            frameon=True,
            facecolor="white",
        )

    # ---- Right Panel: 5W -> 6W Before/After Paired Bars ----
    bar_labels: list[str] = []
    vals_5w: list[float] = []
    vals_6w: list[float] = []
    closests: list[str] = []

    ho_map = _as_map(sec3.get("unseen_holdouts_5w_to_6w_closure"))
    for hk in sorted(ho_map.keys()):
        hv = _as_map(ho_map.get(hk))
        o5 = _as_map(hv.get("ood_5w"))
        o6 = _as_map(hv.get("ood_6w"))
        v5, v6 = _to_raw_float(o5.get("atlas_ood_ratio")), _to_raw_float(o6.get("atlas_ood_ratio"))
        if v5 is not None and v6 is not None:
            bar_labels.append(_short_world(hk))
            vals_5w.append(v5)
            vals_6w.append(v6)
            closests.append(str(o6.get("closest_cluster", "?")))

    for wk, wd in worlds:
        role = str(wd.get("role", ""))
        if role in ("ladder", "contrast"):
            c = _as_map(wd.get("consensus_060"))
            o5 = _as_map(c.get("ood_5w"))
            o6 = _as_map(c.get("ood_6w"))
            v5, v6 = _to_raw_float(o5.get("atlas_ood_ratio")), _to_raw_float(o6.get("atlas_ood_ratio"))
            if v5 is not None and v6 is not None:
                bar_labels.append(_short_world(wk))
                vals_5w.append(v5)
                vals_6w.append(v6)
                closests.append(str(o6.get("closest_cluster", "?")))

    corp_5 = [
        _to_raw_float(_as_map(_as_map(wd.get("consensus_060")).get("ood_5w")).get("atlas_ood_ratio"))
        for _, wd in worlds if str(wd.get("role", "")) == "corpus"
    ]
    corp_6 = [
        _to_raw_float(_as_map(_as_map(wd.get("consensus_060")).get("ood_6w")).get("atlas_ood_ratio"))
        for _, wd in worlds if str(wd.get("role", "")) == "corpus"
    ]
    c5_ok = [v for v in corp_5 if v is not None]
    c6_ok = [v for v in corp_6 if v is not None]
    if c5_ok and c6_ok:
        bar_labels.append(f"Corpus Mean (n={len(c5_ok)})")
        vals_5w.append(float(np.mean(c5_ok)))
        vals_6w.append(float(np.mean(c6_ok)))
        closests.append("group")

    if not bar_labels:
        _draw_placeholder(ax_bar, "(B) 5W → 6W Axis 1 OOD Ratio", "No closure bar data available")
    else:
        yb = np.arange(len(bar_labels), dtype=np.float64)
        bh = 0.36
        b5 = ax_bar.barh(yb - bh / 2.0, vals_5w, height=bh, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.5, label="5W Atlas", zorder=3)
        b6 = ax_bar.barh(yb + bh / 2.0, vals_6w, height=bh, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="6W Atlas", zorder=3)
        ax_bar.axvline(1.0, color=_OI_VERMILION, linestyle="--", linewidth=1.4, label="Boundary = 1.0", zorder=4)

        xmax_b = max(max(vals_5w + vals_6w, default=2.0) * 1.28, 1.5)
        for bar, v in zip(b5, vals_5w):
            ax_bar.text(v + xmax_b * 0.015, bar.get_y() + bar.get_height() / 2.0, _fmt_num(v, 2), va="center", ha="left", fontsize=7.6, color="#9a3412")
        for bar, v, cl in zip(b6, vals_6w, closests):
            ax_bar.text(v + xmax_b * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{_fmt_num(v, 2)} ({cl})", va="center", ha="left", fontsize=7.6, color=_OI_BLUE, fontweight="bold")

        ax_bar.set_yticks(yb)
        ax_bar.set_yticklabels(bar_labels, fontsize=8.4)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0.0, xmax_b)
        ax_bar.set_xlabel("Axis 1: Atlas OOD Ratio", fontsize=9.8, fontweight="bold")
        ax_bar.set_title("(B) Unseen Holdout, Ladder & Contrast Closure (5W → 6W)", fontsize=10.8, fontweight="bold", pad=10)
        _style_axis(ax_bar, grid_axis="x")
        ax_bar.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    # Audit footer box dynamically bound from sec3
    exp_a = _as_map(sec3.get("atlas_6w_expansion_audit"))
    lat_s = _as_map(sec3.get("latency_summary"))
    drift_txt = _fmt_sci_or_num(exp_a.get("max_existing_5_cluster_threshold_drift"), 4)
    rt_txt = _fmt_sci_or_num(exp_a.get("roundtrip_max_abs_diff"), 4)
    bn_q = bn.get("n_quadrant_broken_noise")
    bn_t = bn.get("n_total")
    bn_txt = f"{bn_q}/{bn_t}" if bn_q is not None and bn_t is not None else "N/A"
    sp_txt = _fmt_num(lat_s.get("mean_axis1_speedup_ratio"), 2)
    audit_footer = (
        f"Existing 5-cluster max drift: {drift_txt}   |   "
        f"6W detector roundtrip max_abs_diff: {rt_txt}   |   "
        f"6W Broken Noise rejected: {bn_txt}   |   "
        f"Mean Axis 1 speedup: {sp_txt}x"
    )
    fig.text(
        0.5, 0.02, audit_footer,
        ha="center", va="bottom", fontsize=8.8, family="monospace", color=_OI_DARK,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.22, wspace=0.30)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Diameter Ladder & Solvability Contrast
# ---------------------------------------------------------------------------


def plot_diameter_ladder_and_solvability(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Section 2 diameter ladder (left) and solvability contrast comparison (right)."""
    out = _ensure_parent(output_path)
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    sec2 = _as_map(summary.get("section2_contrasts_and_ladders"))
    dl = _as_map(sec2.get("diameter_ladder"))
    sc = _as_map(sec2.get("solvability_contrast"))

    fig, (ax_lad, ax_sol) = plt.subplots(
        1, 2, figsize=(16.2, 6.8), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    fig.patch.set_facecolor("white")
    title = "Section 2: Cayley Diameter Ladder & Solvability Contrast"

    # ---- Left Panel: Diameter Ladder ----
    rows = [_as_map(r) for r in _as_list(dl.get("rows"))]
    if not rows:
        _draw_placeholder(ax_lad, "(A) Diameter Ladder (OOD Ratio)", "No diameter_ladder rows available")
    else:
        rows_s = sorted(rows, key=lambda r: _to_raw_float(r.get("diameter"), 0.0) or 0.0)
        ds = [_to_raw_float(r.get("diameter"), 0.0) or 0.0 for r in rows_s]
        gt5 = [_to_raw_float(_as_map(r.get("gt_ood_5w")).get("atlas_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        cs5 = [_to_raw_float(_as_map(r.get("consensus_ood_5w")).get("atlas_ood_ratio"), 0.0) or 0.0 for r in rows_s]
        cs6 = [_to_raw_float(_as_map(r.get("consensus_ood_6w")).get("atlas_ood_ratio"), 0.0) or 0.0 for r in rows_s]

        rho_gt = _fmt_num(dl.get("spearman_rho_gt_atlas_5w"), 3)
        rho_cs = _fmt_num(dl.get("spearman_rho_consensus_atlas_5w"), 3)

        ax_lad.plot(ds, gt5, color=_OI_VERMILION, marker="D", markersize=7.5, linewidth=2.2, label=f"GT 5W (ρ={rho_gt})", zorder=4)
        ax_lad.plot(ds, cs5, color=_OI_ORANGE, marker="o", markersize=7.5, linewidth=2.2, label=f"Consensus 5W (ρ={rho_cs})", zorder=5)
        ax_lad.plot(ds, cs6, color=_OI_BLUE, marker="s", markersize=7.0, linewidth=2.0, linestyle="--", label="Consensus 6W", zorder=5)

        # Dynamically plot any gt_only_reference_* entry
        ref_pts: list[tuple[float, float]] = []
        for rk, rv in sorted(dl.items()):
            if rk.startswith("gt_only_reference") and isinstance(rv, Mapping):
                rd = _to_raw_float(rv.get("diameter"))
                ro = _to_raw_float(_as_map(rv.get("ood_5w")).get("atlas_ood_ratio"))
                if rd is not None and ro is not None:
                    ref_pts.append((rd, ro))
        if ref_pts:
            ax_lad.scatter(
                [p[0] for p in ref_pts], [p[1] for p in ref_pts],
                color=_OI_PURPLE, marker="*", s=180, edgecolor="#0f172a", linewidth=0.7,
                label="GT-only large-diam ref", zorder=6,
            )
            for rd, ro in ref_pts:
                ax_lad.annotate(
                    f"d={int(rd)}\n{_fmt_num(ro, 2)}",
                    (rd, ro), textcoords="offset points", xytext=(-6, -24),
                    ha="center", fontsize=7.6, color=_OI_PURPLE, fontweight="bold",
                )

        for idx_g, (d, v) in enumerate(zip(ds, gt5)):
            y_off = -14 if (idx_g < len(cs5) and 0.0 < (cs5[idx_g] - v) < 0.35) else 8
            ax_lad.annotate(
                _fmt_num(v, 2),
                (d, v),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=7.5,
                color=_OI_VERMILION,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.5},
            )
        for d, v in zip(ds, cs6):
            ax_lad.annotate(_fmt_num(v, 2), (d, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.5, color=_OI_BLUE)

        ax_lad.axhline(1.0, color="#dc2626", linestyle=":", linewidth=1.4, label="OOD boundary = 1.0")
        all_y_l = gt5 + cs5 + cs6 + [p[1] for p in ref_pts]
        ax_lad.set_ylim(0.0, max(max(all_y_l, default=3.0) * 1.24, 2.0))
        ax_lad.set_xlabel("Cayley Graph Diameter", fontsize=9.8, fontweight="bold")
        ax_lad.set_ylabel("Atlas OOD Ratio", fontsize=9.8, fontweight="bold")
        ax_lad.set_title("(A) Diameter Ladder (GT vs Consensus 5W / 6W)", fontsize=10.8, fontweight="bold", pad=10)
        _style_axis(ax_lad, grid_axis="y")
        ax_lad.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # ---- Right Panel: Solvability Contrast ----
    s_rows = [_as_map(r) for r in _as_list(sc.get("rows"))]
    if not s_rows:
        _draw_placeholder(ax_sol, "(B) Solvability Contrast", "No solvability_contrast rows available")
    else:
        n_s = len(s_rows)
        xs = np.arange(n_s, dtype=np.float64)
        metric_specs = [
            ("TF eval", _OI_BLUE),
            ("GRU eval", _OI_GREEN),
            ("CNN eval", _OI_ORANGE),
            ("SEL@0.60 cal", _OI_SKY),
            ("DIAG lat cal", _OI_PURPLE),
            ("Track G M1", _OI_VERMILION),
        ]
        width = 0.13
        offsets = (np.arange(len(metric_specs)) - (len(metric_specs) - 1) / 2.0) * width

        series: list[list[float]] = [[] for _ in metric_specs]
        xlabels_s: list[str] = []
        for r in s_rows:
            wk = str(r.get("world_key", "?"))
            solv = r.get("solvable")
            dl_len = r.get("derived_length")
            tag = "solv" if solv is True else ("non-solv" if solv is False else "?")
            if solv is False and dl_len is None:
                xlabels_s.append(f"{_short_world(wk)}\n(non-solv)")
            else:
                dl_s = f"L={dl_len}" if dl_len is not None else "L=N/A"
                xlabels_s.append(f"{_short_world(wk)}\n({tag}, {dl_s})")

            ba = _as_map(r.get("body_eval_acc"))
            w1 = _as_map(sec1.get(wk))
            sel_cal = _to_raw_float(_as_map(w1.get("consensus_060")).get("gt_cal"), 0.0) or 0.0
            diag_cal = _to_raw_float(_as_map(w1.get("diagnostic_latent_only_060")).get("gt_cal"), 0.0) or 0.0
            tg_m1 = _to_raw_float(r.get("track_g_mode1_matched"), 0.0) or 0.0

            vals = [
                _to_raw_float(ba.get("transformer"), 0.0) or 0.0,
                _to_raw_float(ba.get("gru"), 0.0) or 0.0,
                _to_raw_float(ba.get("pair_cnn"), 0.0) or 0.0,
                sel_cal,
                diag_cal,
                tg_m1,
            ]
            for j, v in enumerate(vals):
                series[j].append(v)

        for j, (mlabel, mcol) in enumerate(metric_specs):
            bars = ax_sol.bar(xs + offsets[j], series[j], width=width * 0.92, color=mcol, edgecolor="#0f172a", linewidth=0.45, label=mlabel, zorder=3)
            for bar, v in zip(bars, series[j]):
                ax_sol.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(v, 0.0) + 0.015,
                    _fmt_num(v, 2),
                    ha="center", va="bottom", fontsize=6.2, rotation=90, color=_OI_DARK,
                )

        ax_sol.set_xticks(xs)
        ax_sol.set_xticklabels(xlabels_s, fontsize=8.4)
        ax_sol.set_ylim(0.0, 1.24)
        ax_sol.set_ylabel("Accuracy / Calibrated Alignment", fontsize=9.8, fontweight="bold")
        ax_sol.set_title("(B) Solvability Contrast: 3 Bodies, Consensus & Track G Mode 1", fontsize=10.8, fontweight="bold", pad=10)
        _style_axis(ax_sol, grid_axis="y")
        ax_sol.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.9, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.22, wspace=0.26)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Dual-Track (Track G Mode 1 & Commutator | Track A Harmonic & Atlas v1)
# ---------------------------------------------------------------------------


def plot_dual_track_g_and_a(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Track G Mode 1 accuracies, commutator norm separation, and Track A / Atlas v1."""
    out = _ensure_parent(output_path)
    sec4 = _as_map(summary.get("section4_track_g_mode1_and_commutator"))
    sec5 = _as_map(summary.get("section5_track_a_and_atlas_v1_schema"))
    fams = _as_map(sec4.get("families"))
    fam_keys = sorted(str(k) for k in fams.keys())

    fig = plt.figure(figsize=(18.0, 6.4), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 1.15, 0.95], wspace=0.30)
    ax_m1 = fig.add_subplot(gs[0, 0])
    ax_cm = fig.add_subplot(gs[0, 1])
    ax_ta = fig.add_subplot(gs[0, 2])
    title = "Dual-Track Verification: Track G (0-Backprop & Commutator) | Track A (Harmonic & Atlas v1)"

    # ---- Left Panel: Track G Mode 1 ----
    if not fam_keys:
        _draw_placeholder(ax_m1, "(A) Track G Mode 1 (0-Backprop)", "No section4 families data")
    else:
        xf = np.arange(len(fam_keys), dtype=np.float64)
        flabels = [_short_family(fk) for fk in fam_keys]
        specs = [
            ("mode1_matched", "Matched", _OI_BLUE),
            ("mode1_scalar", "Scalar Diff", _OI_VERMILION),
            ("mode1_rewired_deg", "Rewired-Deg", _OI_ORANGE),
            ("mode1_rewired_er", "Rewired-ER", _OI_SLATE),
        ]
        bw = 0.19
        offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * bw
        for j, (skey, slbl, scol) in enumerate(specs):
            vals = [_to_raw_float(_as_map(fams.get(fk)).get(skey), 0.0) or 0.0 for fk in fam_keys]
            bars = ax_m1.bar(xf + offs[j], vals, width=bw * 0.92, color=scol, edgecolor="#0f172a", linewidth=0.45, label=slbl, zorder=3)
            if skey == "mode1_matched":
                for bar, v in zip(bars, vals):
                    ax_m1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, _fmt_num(v, 2), ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=_OI_BLUE)
        ax_m1.set_xticks(xf)
        ax_m1.set_xticklabels(flabels, fontsize=7.6, rotation=24, ha="right")
        ax_m1.set_ylim(0.0, 1.18)
        ax_m1.set_ylabel("Mode 1 Exact Accuracy", fontsize=9.5, fontweight="bold")
        ax_m1.set_title("(A) Track G Mode 1 (0-Backprop) Causal Controls", fontsize=10.5, fontweight="bold", pad=10)
        _style_axis(ax_m1, grid_axis="y")
        ax_m1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, frameon=True, facecolor="white")

    # ---- Middle Panel: Commutator Norm (log scale) ----
    if not fam_keys:
        _draw_placeholder(ax_cm, "(B) Executor Commutator Norm", "No section4 families data")
    else:
        xf = np.arange(len(fam_keys), dtype=np.float64)
        flabels = [_short_family(fk) for fk in fam_keys]
        comms: list[float] = []
        ccols: list[str] = []
        for fk in fam_keys:
            fd = _as_map(fams.get(fk))
            cv = _to_raw_float(fd.get("commutator_norm"), 0.0) or 0.0
            comms.append(max(cv, 1e-16))
            ccols.append(_OI_VERMILION if bool(fd.get("is_non_abelian", cv > 1e-6)) else _OI_GREEN)

        bars = ax_cm.bar(xf, comms, width=0.58, color=ccols, edgecolor="#0f172a", linewidth=0.55, zorder=3)
        ax_cm.set_yscale("log")
        ymin_c = min(min(comms) * 0.08, 1e-14)
        ymax_c = max(max(comms) * 5e4, 1e5)
        ax_cm.set_ylim(ymin_c, ymax_c)
        for bar, v in zip(bars, comms):
            ax_cm.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 2.2,
                _fmt_sci_or_num(v, 2),
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=_OI_DARK,
            )
        ax_cm.set_xticks(xf)
        ax_cm.set_xticklabels(flabels, fontsize=7.6, rotation=24, ha="right")
        ax_cm.set_ylabel("||[Q_a, Q_b]||_F (log scale)", fontsize=9.5, fontweight="bold")
        ax_cm.set_title("(B) Commutator Norm: Abelian vs Non-Abelian", fontsize=10.5, fontweight="bold", pad=10)
        _style_axis(ax_cm, grid_axis="y")

        iso = _as_map(sec4.get("undirected_isomorphism_control"))
        if iso:
            diff_txt = _fmt_sci_or_num(iso.get("gt_axis1_ood_diff"), 4)
            ratio_v = _to_raw_float(iso.get("commutator_norm_ratio"))
            ratio_txt = f"{ratio_v:.2e}x" if ratio_v is not None else "N/A"
            ax_cm.text(
                0.5, 0.96,
                f"Undirected iso Axis-1 diff: {diff_txt}\nCommutator ratio: {ratio_txt}",
                transform=ax_cm.transAxes, ha="center", va="top", fontsize=7.6,
                family="monospace", color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )
        leg_cm = [
            Patch(facecolor=_OI_GREEN, edgecolor="#0f172a", linewidth=0.5, label="Abelian"),
            Patch(facecolor=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.5, label="Non-Abelian"),
        ]
        ax_cm.legend(handles=leg_cm, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, frameon=True, facecolor="white")

    # ---- Right Panel: Track A anchored_harmonic & Atlas v1 Summary ----
    ta = _as_map(sec5.get("track_a_anchored_harmonic"))
    av1 = _as_map(sec5.get("atlas_v1_transition_schema"))
    if not ta:
        _draw_placeholder(ax_ta, "(C) Track A anchored_harmonic", "No track_a_anchored_harmonic data")
    else:
        ri = _as_map(ta.get("random_init"))
        tr = _as_map(ta.get("trained"))
        lat_dim = _to_raw_float(ta.get("latent_dim"), 1.0) or 1.0
        er_ri = _to_raw_float(_as_map(ri.get("health")).get("effective_rank"), 0.0) or 0.0
        er_tr = _to_raw_float(_as_map(tr.get("health")).get("effective_rank"), 0.0) or 0.0

        cats = ["direct_acc", "probe_acc", f"eff_rank/{int(lat_dim)}"]
        v_ri = [
            _to_raw_float(ri.get("direct_acc"), 0.0) or 0.0,
            _to_raw_float(ri.get("probe_acc"), 0.0) or 0.0,
            er_ri / max(lat_dim, 1.0),
        ]
        v_tr = [
            _to_raw_float(tr.get("direct_acc"), 0.0) or 0.0,
            _to_raw_float(tr.get("probe_acc"), 0.0) or 0.0,
            er_tr / max(lat_dim, 1.0),
        ]
        xt = np.arange(len(cats), dtype=np.float64)
        bt = 0.34
        b1 = ax_ta.bar(xt - bt / 2.0, v_ri, width=bt, color=_OI_SLATE, edgecolor="#0f172a", linewidth=0.5, label="random_init", zorder=3)
        b2 = ax_ta.bar(xt + bt / 2.0, v_tr, width=bt, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="trained", zorder=3)
        for bars, raw_er in ((b1, er_ri), (b2, er_tr)):
            for idx_b, bar in enumerate(bars):
                hv = float(bar.get_height())
                lbl = _fmt_num(hv, 3) if idx_b < 2 else f"{_fmt_num(raw_er, 1)}"
                ax_ta.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.015, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_OI_DARK)

        ax_ta.set_xticks(xt)
        ax_ta.set_xticklabels(cats, fontsize=8.4)
        ax_ta.set_ylim(0.0, max(max(v_ri + v_tr, default=0.4) * 1.45, 0.55))
        ax_ta.set_ylabel("Accuracy / Normalized Rank", fontsize=9.5, fontweight="bold")
        ax_ta.set_title("(C) Track A anchored_harmonic & Atlas v1", fontsize=10.5, fontweight="bold", pad=10)
        _style_axis(ax_ta, grid_axis="y")
        ax_ta.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

        # Atlas v1 schema box inside panel (C) top-right
        if av1:
            nw = av1.get("n_worlds_verified", "?")
            tot_rec = av1.get("total_transition_records")
            if tot_rec is None:
                tot_rec = sum(int(_as_map(w).get("n_records", 0)) for w in _as_map(av1.get("per_world")).values())
            mul_ok = av1.get("all_exact_group_mul_ok")
            box_txt = (
                f"atlas-v1 schema\n"
                f"worlds: {nw}\n"
                f"records: {int(tot_rec):,}\n"
                f"mul_ok: {mul_ok}"
            )
            ax_ta.text(
                0.97, 0.96, box_txt,
                transform=ax_ta.transAxes, ha="right", va="top", fontsize=7.4,
                family="monospace", color=_OI_DARK,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ecfdf5" if mul_ok else "#f8fafc", "edgecolor": "#6ee7b7" if mul_ok else "#cbd5e1"},
            )

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.25)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Standalone HTML Report Generator
# ---------------------------------------------------------------------------


def render_group_ood_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, Path] | Sequence[Path],
    output_path: str | Path,
) -> Path:
    """Render standalone single-file HTML report with base64-embedded PNGs (zero CDN)."""
    out = _ensure_parent(output_path)

    if isinstance(image_paths, Mapping):
        img_items = [(str(k), Path(v)) for k, v in image_paths.items()]
    else:
        img_items = [(Path(p).stem, Path(p)) for p in image_paths]

    gates = _as_map(summary.get("gates"))
    cfg = _as_map(summary.get("config"))
    rt = _as_map(summary.get("runtime"))
    ra = _as_map(summary.get("resume_audit"))
    sec1 = _as_map(summary.get("section1_worlds_and_bodies"))
    sec3 = _as_map(summary.get("section3_5w_to_6w_closure"))
    sec4 = _as_map(summary.get("section4_track_g_mode1_and_commutator"))
    sec5 = _as_map(summary.get("section5_track_a_and_atlas_v1_schema"))
    worlds = _sorted_worlds(sec1)

    gate_ids = [g for g in _GATE_ORDER if g in gates] or sorted(str(k) for k in gates.keys())
    gate_cards: list[str] = []
    for gid in gate_ids:
        gd = _as_map(gates.get(gid))
        st = _gate_status(gd)
        detail_parts = []
        for dk, dv in sorted(gd.items()):
            if dk in ("status", "quick_mode", "per_world", "per_family"):
                continue
            detail_parts.append(f"{html.escape(str(dk))}: {html.escape(_fmt(dv, 4) if isinstance(dv, (int, float)) else str(dv))}")
        detail_html = "<br>".join(detail_parts[:5]) if detail_parts else "No details recorded"
        gate_cards.append(
            f'<div class="gate-card {st.lower()}">'
            f'<div class="gate-head"><strong>{html.escape(gid)}</strong> {_status_badge(st)}</div>'
            f'<div class="gate-detail">{detail_html}</div>'
            "</div>"
        )

    # Dynamic notes
    notes = _build_dynamic_notes(summary)
    notes_html = ""
    if notes:
        items_html = "".join(
            f'<div class="note-box"><strong>{html.escape(t)}:</strong> {body}</div>'
            for t, body in notes
        )
        notes_html = f'<section><h2>Dynamic Scientific Boundary Notes</h2>{items_html}</section>'

    # World table rows
    w_rows: list[str] = []
    for wk, wd in worlds:
        bodies = _as_map(wd.get("bodies"))
        c = _as_map(wd.get("consensus_060"))
        st = _as_map(c.get("stats"))
        o5 = _as_map(c.get("ood_5w"))
        o6 = _as_map(c.get("ood_6w"))
        sel = _as_map(wd.get("selected_layers"))
        sel_str = ", ".join(html.escape(str(v)) for v in sel.values()) if sel else "N/A"
        w_rows.append(
            "<tr>"
            f"<td><code>{html.escape(wk)}</code></td>"
            f"<td>{html.escape(str(wd.get('role', 'N/A')))}</td>"
            f"<td>{_fmt(wd.get('diameter'))}</td>"
            f"<td>{_fmt_num(_as_map(bodies.get('transformer')).get('eval_acc'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(bodies.get('gru')).get('eval_acc'), 4)}</td>"
            f"<td>{_fmt_num(_as_map(bodies.get('pair_cnn')).get('eval_acc'), 4)}</td>"
            f"<td><small>{sel_str}</small></td>"
            f"<td>{_fmt_num(st.get('lcc_ratio'), 3)}</td>"
            f"<td>{_fmt_num(st.get('isolated_ratio'), 3)}</td>"
            f"<td>{_fmt_num(c.get('gt_cal'), 4)}</td>"
            f"<td>{_fmt_num(c.get('gt_f1'), 4)}</td>"
            f"<td>{_fmt_num(o5.get('atlas_ood_ratio'), 3)}</td>"
            f"<td>{_fmt_num(o6.get('atlas_ood_ratio'), 3)} ({html.escape(str(o6.get('closest_cluster', 'N/A')))})</td>"
            "</tr>"
        )

    # Track G table rows
    fams = _as_map(sec4.get("families"))
    tg_rows: list[str] = []
    for fk in sorted(str(k) for k in fams.keys()):
        fd = _as_map(fams.get(fk))
        lat_r = _as_map(fd.get("cpu_latency")).get("mode1_vs_neural_latency_ratio")
        tg_rows.append(
            "<tr>"
            f"<td><code>{html.escape(fk)}</code></td>"
            f"<td><strong>{_fmt_num(fd.get('mode1_matched'), 4)}</strong></td>"
            f"<td>{_fmt_num(fd.get('mode1_scalar'), 4)}</td>"
            f"<td>{_fmt_num(fd.get('mode1_rewired_deg'), 4)}</td>"
            f"<td>{_fmt_num(fd.get('mode1_rewired_er'), 4)}</td>"
            f"<td>{_fmt_sci_or_num(fd.get('commutator_norm'), 4)}</td>"
            f"<td>{_fmt_num(lat_r, 2)}x</td>"
            "</tr>"
        )

    # Track A & Atlas v1 summary
    ta = _as_map(sec5.get("track_a_anchored_harmonic"))
    av1 = _as_map(sec5.get("atlas_v1_transition_schema"))
    exp_a = _as_map(sec3.get("atlas_6w_expansion_audit"))
    bn = _as_map(sec3.get("broken_noise_6w"))
    lat_s = _as_map(sec3.get("latency_summary"))
    iso = _as_map(sec4.get("undirected_isomorphism_control"))
    tot_rec = av1.get("total_transition_records")
    if tot_rec is None and av1:
        tot_rec = sum(int(_as_map(w).get("n_records", 0)) for w in _as_map(av1.get("per_world")).values())

    # Figures
    fig_titles = {
        "group_bodies_and_consensus": "Figure 1 — 3-Body Accuracy & Consensus Ghost Quality",
        "five_to_six_world_fault_closure": "Figure 2 — 5W → 6W Atlas Expansion & Fault Closure",
        "diameter_ladder_and_solvability": "Figure 3 — Diameter Ladder & Solvability Contrast",
        "dual_track_g_commutator_and_a_harmonic": "Figure 4 — Track G Mode 1, Commutator & Track A Harmonic / Atlas v1",
    }
    fig_blocks: list[str] = []
    for fkey, fpath in img_items:
        if not fpath.is_file():
            continue
        b64 = _encode_png_base64(fpath)
        ftitle = html.escape(fig_titles.get(fpath.stem, fkey))
        fig_blocks.append(
            f'<figure><figcaption>{ftitle}</figcaption>'
            f'<img alt="{ftitle}" src="data:image/png;base64,{b64}"/></figure>'
        )

    schema_ver = html.escape(str(summary.get("schema_version", "unknown")))
    sampling_ver = html.escape(str(cfg.get("ghost_state_sampling_version", "N/A")))
    device_str = html.escape(str(rt.get("device", "N/A")))
    n_uniq = _fmt(cfg.get("n_unique_worlds", len(worlds)))
    n_res = _fmt(ra.get("n_resumed", "N/A"))
    n_tr = _fmt(ra.get("n_trained", "N/A"))
    elapsed_str = _fmt_num(summary.get("total_elapsed_sec"), 2)

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Project Ghost — World #6 (Non-Abelian Finite Groups) Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1e293b; background: #f8fafc; line-height: 1.45; }}
h1 {{ margin-bottom: 6px; color: #0f172a; }}
h2 {{ margin-top: 26px; border-bottom: 2px solid #cbd5e1; padding-bottom: 4px; color: #0f172a; font-size: 1.15rem; }}
.meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin: 14px 0; }}
.meta-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 12px; font-size: 0.88rem; }}
.meta-label {{ color: #64748b; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
.gate-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 12px 0; }}
.gate-card {{ background: #fff; border: 1px solid #cbd5e1; border-left: 5px solid #64748b; border-radius: 6px; padding: 10px 12px; }}
.gate-card.pass {{ border-left-color: #009E73; }}
.gate-card.fail {{ border-left-color: #D55E00; }}
.gate-card.partial {{ border-left-color: #E69F00; }}
.gate-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
.gate-detail {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem; color: #475569; }}
.badge {{ padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; color: #fff; }}
.badge.pass {{ background: #009E73; }}
.badge.fail {{ background: #D55E00; }}
.badge.partial {{ background: #E69F00; color: #0f172a; }}
.badge.info {{ background: #64748b; }}
.note-box {{ background: #fff7ed; border: 1px solid #fdba74; border-left: 4px solid #D55E00; padding: 8px 12px; border-radius: 4px; margin: 6px 0; font-size: 0.85rem; }}
figure {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; margin: 14px 0; }}
figcaption {{ font-weight: 700; margin-bottom: 8px; color: #0f172a; }}
img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.80rem; margin: 10px 0; }}
th, td {{ border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; }}
th {{ background: #f1f5f9; font-weight: 700; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; }}
</style>
</head>
<body>
<h1>Project Ghost — World #6 (Non-Abelian Finite Groups) Observatory Report</h1>
<div class="meta-grid">
  <div class="meta-card"><div class="meta-label">Schema</div><div><code>{schema_ver}</code></div></div>
  <div class="meta-card"><div class="meta-label">Sampling Version</div><div><code>{sampling_ver}</code></div></div>
  <div class="meta-card"><div class="meta-label">Device</div><div><code>{device_str}</code></div></div>
  <div class="meta-card"><div class="meta-label">Unique Worlds</div><div>{n_uniq}</div></div>
  <div class="meta-card"><div class="meta-label">Resumed / Trained</div><div>{n_res} / {n_tr}</div></div>
  <div class="meta-card"><div class="meta-label">Elapsed (s)</div><div>{elapsed_str}</div></div>
</div>

<section>
  <h2>Pre-Registered Gates</h2>
  <div class="gate-grid">{''.join(gate_cards) or '<div class="gate-card">No gates recorded.</div>'}</div>
</section>

{notes_html}

<section>
  <h2>Figures</h2>
  {''.join(fig_blocks) or '<p>No figures generated.</p>'}
</section>

<section>
  <h2>Section 1 — Worlds, 3 Bodies, Consensus &amp; 5W/6W OOD</h2>
  <table>
    <thead>
      <tr>
        <th>world_key</th><th>role</th><th>diam</th>
        <th>TF</th><th>GRU</th><th>PairCNN</th>
        <th>selected_layers</th><th>LCC</th><th>iso</th>
        <th>gt_cal</th><th>gt_f1</th><th>5W OOD</th><th>6W OOD (closest)</th>
      </tr>
    </thead>
    <tbody>{''.join(w_rows) or '<tr><td colspan="13">No world records available.</td></tr>'}</tbody>
  </table>
</section>

<section>
  <h2>Section 3 — 5W → 6W Atlas Audit</h2>
  <div class="meta-grid">
    <div class="meta-card"><div class="meta-label">Existing 5-Cluster Max Drift</div><div><code>{_fmt_sci_or_num(exp_a.get('max_existing_5_cluster_threshold_drift'), 4)}</code></div></div>
    <div class="meta-card"><div class="meta-label">6W Roundtrip max_abs_diff</div><div><code>{_fmt_sci_or_num(exp_a.get('roundtrip_max_abs_diff'), 4)}</code></div></div>
    <div class="meta-card"><div class="meta-label">Broken Noise 6W Rejected</div><div>{_fmt(bn.get('n_quadrant_broken_noise'))} / {_fmt(bn.get('n_total'))}</div></div>
    <div class="meta-card"><div class="meta-label">Mean Axis 1 Speedup</div><div>{_fmt_num(lat_s.get('mean_axis1_speedup_ratio'), 2)}x</div></div>
  </div>
</section>

<section>
  <h2>Section 4 — Track G Mode 1 (0-Backprop) &amp; Commutator Separation</h2>
  <table>
    <thead>
      <tr><th>family</th><th>matched</th><th>scalar</th><th>rewired_deg</th><th>rewired_er</th><th>commutator_norm</th><th>CPU lat ratio</th></tr>
    </thead>
    <tbody>{''.join(tg_rows) or '<tr><td colspan="7">No Track G family records available.</td></tr>'}</tbody>
  </table>
  <p><small>Undirected isomorphism control — <code>gt_axis1_ood_diff</code>: <code>{_fmt_sci_or_num(iso.get('gt_axis1_ood_diff'), 4)}</code>,
  <code>commutator_norm_ratio</code>: <code>{_fmt_sci_or_num(iso.get('commutator_norm_ratio'), 4)}</code></small></p>
</section>

<section>
  <h2>Section 5 — Track A anchored_harmonic &amp; ghost-atlas-v1 Schema</h2>
  <div class="meta-grid">
    <div class="meta-card"><div class="meta-label">direct_acc (rand → trained)</div><div>{_fmt_num(_as_map(ta.get('random_init')).get('direct_acc'), 4)} → {_fmt_num(_as_map(ta.get('trained')).get('direct_acc'), 4)}</div></div>
    <div class="meta-card"><div class="meta-label">probe_acc (rand → trained)</div><div>{_fmt_num(_as_map(ta.get('random_init')).get('probe_acc'), 4)} → {_fmt_num(_as_map(ta.get('trained')).get('probe_acc'), 4)}</div></div>
    <div class="meta-card"><div class="meta-label">effective_rank (rand → trained)</div><div>{_fmt_num(_as_map(_as_map(ta.get('random_init')).get('health')).get('effective_rank'), 2)} → {_fmt_num(_as_map(_as_map(ta.get('trained')).get('health')).get('effective_rank'), 2)}</div></div>
    <div class="meta-card"><div class="meta-label">atlas-v1 Verified Worlds / Records</div><div>{_fmt(av1.get('n_worlds_verified'))} / {_fmt(tot_rec)} (mul_ok={_fmt(av1.get('all_exact_group_mul_ok'))})</div></div>
  </div>
</body>
</html>
"""
    out.write_text(html_text, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Orchestration & Read-Only CLI
# ---------------------------------------------------------------------------


def render_all_group_ood_artifacts(
    summary_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Render all 4 PNG figures and standalone ``report.html`` strictly read-only."""
    summary = _as_map(summary_path) if isinstance(summary_path, Mapping) else _load_summary(summary_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1 = plot_group_bodies_and_consensus(summary, out_dir / "group_bodies_and_consensus.png")
    fig2 = plot_five_to_six_world_fault_closure(summary, out_dir / "five_to_six_world_fault_closure.png")
    fig3 = plot_diameter_ladder_and_solvability(summary, out_dir / "diameter_ladder_and_solvability.png")
    fig4 = plot_dual_track_g_and_a(summary, out_dir / "dual_track_g_commutator_and_a_harmonic.png")

    image_paths = {
        "group_bodies_and_consensus": fig1,
        "five_to_six_world_fault_closure": fig2,
        "diameter_ladder_and_solvability": fig3,
        "dual_track_g_commutator_and_a_harmonic": fig4,
    }
    report = render_group_ood_html_report(summary, image_paths, out_dir / "report.html")
    return {**image_paths, "report": report}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render World #6 (exp15) group OOD figures and standalone HTML report (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=_DEFAULT_SUMMARY_PATH,
        help="Path to exp15 summary.json (never modified).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to summary JSON parent directory).",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        default=True,
        help="Read-only rendering mode (default: True; never modifies summary.json).",
    )
    args = parser.parse_args(argv)
    out_dir = args.summary_json.parent if args.output_dir is None else args.output_dir
    rendered = render_all_group_ood_artifacts(args.summary_json, out_dir)
    print(f"Rendered report: {rendered['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
