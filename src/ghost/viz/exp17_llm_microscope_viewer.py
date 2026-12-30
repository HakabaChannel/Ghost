"""Headless visualization and standalone HTML report builder for ``exp17_llm_microscope``.

Renders 4 high-resolution (300 DPI) Okabe-Ito colorblind-safe figures and a
self-contained base64-embedded ``report.html`` strictly from ``summary.json``
(read-only).

Hard invariants (INV-1 / P-6):
- Forces ``matplotlib.use("Agg")`` before importing ``pyplot``.
- ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, ``torch``,
  ``transformers``, or ``ghost.probe``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- 100% dynamic data binding from ``summary.json`` (no hardcoded run numbers,
  model names, scenario IDs, or outcome comments).
- Pure NumPy Mann-Whitney U AUROC (with exact average-rank tie handling).
- Graceful fallback for minimal, legacy, OFAT-absent, 6W-absent, or pilot payloads.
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
import matplotlib.patches as mpatches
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

_SERIES_COLORS: tuple[str, ...] = (
    _OI_VERMILION,
    _OI_ORANGE,
    _OI_PURPLE,
    _OI_BLUE,
    _OI_GREEN,
    _OI_SKY,
    _OI_SLATE,
)

_SERIES_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X")


# ---------------------------------------------------------------------------
# Pure helpers (safe parsing, zero-normalization, pure-NumPy Mann-Whitney AUROC)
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


def _clean_text_zero(text: str) -> str:
    """Defense-in-depth sanitizer removing any accidental signed zeros."""
    for pat, repl in (
        ("-0.0000", "0.0000"),
        ("-0.000", "0.000"),
        ("-0.00", "0.00"),
        ("-0.0%", "0.0%"),
    ):
        text = text.replace(pat, repl)
    return text


def _short_label(raw: str, max_len: int = 24) -> str:
    text = str(raw).replace("__", " / ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-indexed average ranks with exact tie handling (pure NumPy)."""
    n = int(values.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _auroc_numpy(labels: Sequence[int | float | bool], scores: Sequence[float]) -> float | None:
    """Compute Mann-Whitney U AUROC strictly in pure NumPy with exact tie handling."""
    y_arr = np.asarray(labels, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    if y_arr.size != s_arr.size or y_arr.size == 0:
        return None
    finite = np.isfinite(s_arr)
    y_arr = y_arr[finite]
    s_arr = s_arr[finite]
    pos_mask = y_arr > 0
    neg_mask = ~pos_mask
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(s_arr)
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    u_stat = pos_rank_sum - 0.5 * float(n_pos * (n_pos + 1))
    auc = u_stat / float(n_pos * n_neg)
    return _normalize_zero(max(0.0, min(1.0, auc)), 8)


def _bidir_auroc_numpy(labels: Sequence[int | float | bool], scores: Sequence[float]) -> float | None:
    """Return bidirectional AUROC = max(auroc, 1 - auroc)."""
    auc = _auroc_numpy(labels, scores)
    if auc is None:
        return None
    return _normalize_zero(max(auc, 1.0 - auc), 8)


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color=_OI_DARK)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
        color="#475569",
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "linewidth": 0.9,
        },
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def _extract_depth_map(summary: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    ds = _as_map(summary.get("depth_summary_eval_normal"))
    if ds:
        return ds, "eval_normal"
    pilot = _as_map(summary.get("pilot_diagnostics"))
    p_ds = _as_map(pilot.get("depth_summary_normal"))
    if p_ds:
        return p_ds, "pilot_normal"
    return {}, "none"


def _sorted_depth_rows(depth_map: Mapping[str, Any]) -> list[tuple[float, Mapping[str, Any]]]:
    rows: list[tuple[float, Mapping[str, Any]]] = []
    for k, v in depth_map.items():
        d = _as_map(v)
        dp = _to_float(d.get("depth_pct"))
        if dp is None:
            dp = _to_float(k)
        if dp is not None:
            rows.append((dp, d))
    rows.sort(key=lambda t: t[0])
    return rows


def _get_gate_info(summary: Mapping[str, Any]) -> tuple[Mapping[str, Any], str, int, int]:
    ge = _as_map(summary.get("gate_evaluation"))
    gates = _as_map(ge.get("gates"))
    verdict = str(ge.get("verdict") or "N/A")
    passed = ge.get("gates_passed_count")
    total = ge.get("gates_total_count")
    if passed is None and gates:
        passed = sum(1 for g in gates.values() if bool(_as_map(g).get("passed")))
    if total is None and gates:
        total = len(gates)
    return gates, verdict, int(passed or 0), int(total or 0)


def _gate_badge_html(passed: Any, true_label: str = "PASS", false_label: str = "FAIL") -> str:
    if passed is True:
        return f'<span class="badge pass">{html.escape(true_label)}</span>'
    if passed is False:
        return f'<span class="badge fail">{html.escape(false_label)}</span>'
    return '<span class="badge info">N/A</span>'


def _verdict_badge_html(verdict: str) -> str:
    v = str(verdict).upper()
    esc = html.escape(verdict)
    if v in ("GO", "PASS"):
        return f'<span class="badge pass">{esc}</span>'
    if v in ("NO_GO", "FAIL"):
        return f'<span class="badge fail">{esc}</span>'
    return f'<span class="badge info">{esc}</span>'


def _format_ofat_label(name: str) -> str:
    return str(name).replace("__", "\n")


def _extract_observed_short(gate_entry: Mapping[str, Any]) -> str:
    obs = _as_map(gate_entry.get("observed"))
    if not obs:
        return "—"
    parts: list[str] = []
    for k, v in sorted(obs.items()):
        if isinstance(v, bool):
            parts.append(f"{k}={v}")
        elif isinstance(v, (int, float)):
            parts.append(f"{k}={_fmt_num(v, 3)}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _partition_commutator_classes(
    per_scenario: Mapping[str, Any],
) -> tuple[dict[str, list[Mapping[str, Any]]], list[str]]:
    """Group scenarios with commutator measurements dynamically by algebra_class."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for entry_raw in per_scenario.values():
        entry = _as_map(entry_raw)
        comm = _as_map(entry.get("commutator"))
        if not comm or _to_float(comm.get("mean_commutator_norm")) is None:
            continue
        cls = str(entry.get("algebra_class") or "unspecified")
        groups.setdefault(cls, []).append(entry)

    # Keep natural order when standard class names appear, without hardcoding metrics
    preferred = ("commutative", "noncommutative")
    ordered = [c for c in preferred if c in groups]
    extras = sorted(c for c in groups.keys() if c not in preferred)
    return groups, ordered + extras


def _compute_commutator_diagnostics(summary: Mapping[str, Any]) -> dict[str, Any]:
    per_sc = _as_map(summary.get("per_scenario"))
    comm_sum = _as_map(summary.get("commutator_summary"))
    groups, cls_order = _partition_commutator_classes(per_sc)

    out: dict[str, Any] = {
        "groups": groups,
        "cls_order": cls_order,
        "noncomm_vs_comm_auroc": _to_float(comm_sum.get("commutator_norm_auroc")),
        "eval_noncomm_vs_comm_auroc": _to_float(comm_sum.get("eval_commutator_norm_auroc")),
        "extra_class_aurocs": {},
    }

    comm_items = groups.get("commutative", [])
    noncomm_items = groups.get("noncommutative", [])
    if out["noncomm_vs_comm_auroc"] is None and comm_items and noncomm_items:
        labels = [0] * len(comm_items) + [1] * len(noncomm_items)
        scores = [
            _to_float(_as_map(e.get("commutator")).get("mean_commutator_norm"), 0.0) or 0.0
            for e in (comm_items + noncomm_items)
        ]
        out["noncomm_vs_comm_auroc"] = _auroc_numpy(labels, scores)

    normal_state = comm_items + noncomm_items
    for cls in cls_order:
        if cls in ("commutative", "noncommutative"):
            continue
        ext_items = groups[cls]
        if normal_state and ext_items:
            labels = [0] * len(normal_state) + [1] * len(ext_items)
            scores = [
                _to_float(_as_map(e.get("commutator")).get("mean_commutator_norm"), 0.0) or 0.0
                for e in (normal_state + ext_items)
            ]
            out["extra_class_aurocs"][cls] = _auroc_numpy(labels, scores)

    return out


# ---------------------------------------------------------------------------
# Figure 1: Depth Trajectory & OFAT Preprocessing Comparison
# ---------------------------------------------------------------------------


def plot_depth_trajectory_and_ofat(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot depth-step consensus trajectory (left) and OFAT preprocessing comparison (right)."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    depth_map, depth_source = _extract_depth_map(summary)
    depth_rows = _sorted_depth_rows(depth_map)
    selected_depth = _to_float(summary.get("selected_depth_pct"))
    ofat = _as_map(summary.get("ofat_preprocess_comparison"))
    ofat_conds = _as_map(ofat.get("conditions"))
    mode_tag = str(summary.get("mode") or "N/A")
    _, verdict, n_pass, n_tot = _get_gate_info(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.16, left=0.06, right=0.98)

    # ---- Left panel: Depth Trajectory ----
    if not depth_rows:
        _draw_placeholder(
            ax_l,
            "(A) Layer-Depth Consensus Trajectory",
            "No depth_summary_eval_normal or pilot depth data available",
        )
    else:
        xs = np.array([r[0] for r in depth_rows], dtype=np.float64)
        raw_y = np.array([_to_float(r[1].get("mean_raw_cal"), np.nan) for r in depth_rows], dtype=np.float64)
        ctrl_y = np.array([_to_float(r[1].get("mean_surface_controlled_cal"), np.nan) for r in depth_rows], dtype=np.float64)
        same_y = np.array([_to_float(r[1].get("same_family_surface_controlled_cal"), np.nan) for r in depth_rows], dtype=np.float64)
        cross_y = np.array([_to_float(r[1].get("cross_family_surface_controlled_cal"), np.nan) for r in depth_rows], dtype=np.float64)

        if np.any(np.isfinite(raw_y)):
            ax_l.plot(xs, raw_y, linestyle="--", marker="^", linewidth=1.8, markersize=6, color=_OI_SLATE, label="RawCAL", zorder=3)
        if np.any(np.isfinite(same_y)):
            ax_l.plot(xs, same_y, linestyle="-.", marker="s", linewidth=1.8, markersize=5.5, color=_OI_GREEN, label="SameFam CtrlCAL", zorder=4)
        if np.any(np.isfinite(cross_y)):
            ax_l.plot(xs, cross_y, linestyle=":", marker="D", linewidth=2.0, markersize=5.5, color=_OI_ORANGE, label="CrossFam CtrlCAL", zorder=4)
        if np.any(np.isfinite(ctrl_y)):
            ax_l.plot(xs, ctrl_y, linestyle="-", marker="o", linewidth=2.8, markersize=7, color=_OI_BLUE, label="CtrlCAL (Layer-0 Masked)", zorder=5)

        min_ctrl_gate = _to_float(cfg.get("gate_min_surface_controlled_cal"))
        if min_ctrl_gate is not None:
            ax_l.axhline(
                min_ctrl_gate,
                color=_OI_VERMILION,
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                label=f"Gate Threshold ({_fmt_num(min_ctrl_gate, 2)})",
                zorder=2,
            )

        # Highlight & annotate selected depth
        sel_row: Mapping[str, Any] | None = None
        sel_x: float | None = None
        if selected_depth is not None:
            for dp, d in depth_rows:
                if abs(dp - selected_depth) < 1e-6:
                    sel_row = d
                    sel_x = dp
                    break
        if sel_row is None and depth_rows:
            # Fallback to max CtrlCAL row when selected_depth is missing
            best_idx = int(np.nanargmax(ctrl_y)) if np.any(np.isfinite(ctrl_y)) else 0
            sel_x, sel_row = depth_rows[best_idx]

        if sel_x is not None and sel_row is not None:
            sel_ctrl = _to_float(sel_row.get("mean_surface_controlled_cal"))
            sel_cross = _to_float(sel_row.get("cross_family_surface_controlled_cal"))
            sel_ret = _to_float(sel_row.get("mean_novel_edge_retention_ratio"))
            sel_p = _to_float(sel_row.get("mean_controlled_p_value"))

            ax_l.axvline(sel_x, color=_OI_BLUE, linestyle=":", linewidth=1.1, alpha=0.55, zorder=1)
            if sel_ctrl is not None:
                ax_l.scatter([sel_x], [sel_ctrl], s=140, facecolors="none", edgecolors=_OI_BLUE, linewidths=1.8, zorder=6)

            note_lines = [f"Selected depth: {_fmt_num(sel_x, 0)}%"]
            if sel_ctrl is not None:
                note_lines.append(f"CtrlCAL = {_fmt_num(sel_ctrl, 4)}")
            if sel_cross is not None:
                note_lines.append(f"CrossFam = {_fmt_num(sel_cross, 4)}")
            if sel_ret is not None:
                note_lines.append(f"Ret = {_fmt_num(sel_ret, 3)}")
            if sel_p is not None:
                note_lines.append(f"p = {_fmt_num(sel_p, 4)}")

            all_finite = np.concatenate([
                a[np.isfinite(a)] for a in (raw_y, ctrl_y, same_y, cross_y) if np.any(np.isfinite(a))
            ]) if any(np.any(np.isfinite(a)) for a in (raw_y, ctrl_y, same_y, cross_y)) else np.array([0.0, 0.5])
            y_max = float(np.max(all_finite))
            y_min = min(0.0, float(np.min(all_finite)))
            y_span = max(0.15, y_max - y_min)
            ax_l.set_ylim(y_min - 0.06 * y_span, y_max + 0.24 * y_span)

            ax_l.text(
                0.98,
                0.97,
                "\n".join(note_lines),
                transform=ax_l.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                color=_OI_DARK,
                bbox={
                    "boxstyle": "round,pad=0.38",
                    "facecolor": "#f0f9ff",
                    "edgecolor": _OI_BLUE,
                    "linewidth": 0.9,
                    "alpha": 0.95,
                },
                zorder=7,
            )

        ax_l.set_xticks(xs)
        ax_l.set_xticklabels([f"{_fmt_num(v, 0)}%" for v in xs], fontsize=8.8)
        ax_l.set_xlabel("Normalized Network Depth (%)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_ylabel("Null-Calibrated Consensus Alignment", fontsize=9.8, fontweight="bold", labelpad=6)
        src_suffix = " (pilot fallback)" if depth_source == "pilot_normal" else ""
        ax_l.set_title(f"(A) Depth-Step Consensus Trajectory{src_suffix}", fontsize=10.8, fontweight="bold", pad=10)
        ax_l.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Right panel: OFAT Preprocessing Comparison ----
    if not ofat_conds:
        _draw_placeholder(
            ax_r,
            "(B) OFAT Preprocessing & Layer-0 Mask Comparison",
            "OFAT preprocessing comparison not included in summary.json",
        )
    else:
        cond_names = list(ofat_conds.keys())
        xr = np.arange(len(cond_names), dtype=np.float64)
        bw = 0.36
        raw_vals = [_to_float(_as_map(ofat_conds[c]).get("mean_raw_cal"), 0.0) or 0.0 for c in cond_names]
        ctrl_vals = [_to_float(_as_map(ofat_conds[c]).get("mean_surface_controlled_cal"), 0.0) or 0.0 for c in cond_names]
        ret_vals = [_to_float(_as_map(ofat_conds[c]).get("mean_novel_edge_retention_ratio")) for c in cond_names]

        b_raw = ax_r.bar(
            xr - bw / 2.0,
            raw_vals,
            width=bw,
            color=_OI_SLATE,
            edgecolor="#0f172a",
            linewidth=0.6,
            label="RawCAL",
            zorder=3,
        )
        b_ctrl = ax_r.bar(
            xr + bw / 2.0,
            ctrl_vals,
            width=bw,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.6,
            label="CtrlCAL",
            zorder=3,
        )

        y_top = max(raw_vals + ctrl_vals + [0.1])
        pad_y = max(0.014, y_top * 0.025)
        for bar, val in zip(b_raw, raw_vals):
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(val, 0.0) + pad_y,
                _fmt_num(val, 3),
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#334155",
            )
        for bar, val, ret in zip(b_ctrl, ctrl_vals, ret_vals):
            lbl = _fmt_num(val, 3)
            if ret is not None:
                lbl += f"\n(Ret {_fmt_num(ret, 2)})"
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(val, 0.0) + pad_y,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=_OI_DARK,
            )

        ax_r.set_ylim(0.0, y_top * 1.30 + 0.04)
        ax_r.set_xticks(xr)
        ax_r.set_xticklabels([_format_ofat_label(c) for c in cond_names], fontsize=8.0)
        ax_r.set_ylabel("Mean Alignment Score", fontsize=9.8, fontweight="bold", labelpad=6)
        ofat_depth = _to_float(ofat.get("selected_depth_pct"))
        depth_tag = f" (depth={_fmt_num(ofat_depth, 0)}%)" if ofat_depth is not None else ""
        ax_r.set_title(f"(B) OFAT Preprocessing & Mask Ablation{depth_tag}", fontsize=10.8, fontweight="bold", pad=10)
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        f"exp17 LLM Microscope ({mode_tag}) — Depth Trajectory & OFAT Preprocessing  |  Gate: {gate_str}",
        fontsize=12.6,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Anomaly Subfamily AUROC & Self-Atlas OOD vs Linear CKA Scatter
# ---------------------------------------------------------------------------


def plot_anomaly_subfamily_and_self_atlas(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot overall + subfamily anomaly AUROCs (left) and Self-Atlas OOD vs Linear CKA scatter (right)."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    anom_sum = _as_map(summary.get("anomaly_summary"))
    per_sc = _as_map(summary.get("per_scenario"))
    gates, _, _, _ = _get_gate_info(summary)
    g5 = _as_map(gates.get("E17-G5"))
    g5_tag = "PASS" if g5.get("passed") is True else ("FAIL" if g5.get("passed") is False else "N/A")

    eval_normal: list[Mapping[str, Any]] = []
    anom_by_family: dict[str, list[Mapping[str, Any]]] = {}
    for raw in per_sc.values():
        sc = _as_map(raw)
        if not sc:
            continue
        if str(sc.get("split")) == "eval_normal":
            eval_normal.append(sc)
        elif int(sc.get("anomaly_label") or 0) == 1 or str(sc.get("split")) == "eval_anomaly":
            fam = str(sc.get("family") or "unknown_anomaly")
            anom_by_family.setdefault(fam, []).append(sc)

    subfamilies = sorted(anom_by_family.keys())

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.18, left=0.06, right=0.98)

    # ---- Left panel: Overall + Subfamily AUROC ----
    group_labels: list[str] = []
    ood_vals: list[float] = []
    cka_vals: list[float] = []
    ent_vals: list[float] = []
    ax2_vals: list[float] = []

    ov_ood = _to_float(anom_sum.get("self_atlas_ood_ratio_auroc"))
    ov_cka = _to_float(anom_sum.get("baseline_neg_linear_cka_auroc"))
    if ov_cka is None:
        ov_cka = _to_float(anom_sum.get("baseline_bidir_linear_cka_auroc"))
    ov_ent = _to_float(anom_sum.get("baseline_bidir_output_entropy_auroc"))
    if ov_ent is None:
        ov_ent = _to_float(anom_sum.get("baseline_output_entropy_auroc"))
    ov_ax2 = _to_float(anom_sum.get("axis2_neg_struct_z_auroc"))

    if any(v is not None for v in (ov_ood, ov_cka, ov_ent, ov_ax2)):
        group_labels.append(f"Overall\n(E17-G5: {g5_tag})")
        ood_vals.append(ov_ood if ov_ood is not None else np.nan)
        cka_vals.append(ov_cka if ov_cka is not None else np.nan)
        ent_vals.append(ov_ent if ov_ent is not None else np.nan)
        ax2_vals.append(ov_ax2 if ov_ax2 is not None else np.nan)

    if eval_normal and subfamilies:
        for fam in subfamilies:
            pos = anom_by_family[fam]
            labels = [0] * len(eval_normal) + [1] * len(pos)
            combined = eval_normal + pos
            s_ood = [_to_float(e.get("self_atlas_ood_ratio"), np.nan) or np.nan for e in combined]
            s_cka = [-(_to_float(e.get("mean_linear_cka"), np.nan) or np.nan) for e in combined]
            s_ent = [_to_float(e.get("mean_output_entropy"), np.nan) or np.nan for e in combined]
            s_ax2 = [-(_to_float(e.get("axis2_struct_z"), np.nan) or np.nan) for e in combined]

            a_ood = _auroc_numpy(labels, s_ood)
            a_cka = _auroc_numpy(labels, s_cka)
            a_ent = _bidir_auroc_numpy(labels, s_ent)
            a_ax2 = _auroc_numpy(labels, s_ax2)

            group_labels.append(f"{_short_label(fam, 20)}\n(n={len(pos)})")
            ood_vals.append(a_ood if a_ood is not None else np.nan)
            cka_vals.append(a_cka if a_cka is not None else np.nan)
            ent_vals.append(a_ent if a_ent is not None else np.nan)
            ax2_vals.append(a_ax2 if a_ax2 is not None else np.nan)

    if not group_labels:
        _draw_placeholder(
            ax_l,
            "(A) Anomaly Separation AUROC by Subfamily",
            "No anomaly_summary or eval_normal/eval_anomaly records available",
        )
    else:
        xg = np.arange(len(group_labels), dtype=np.float64)
        bw = 0.19
        series = [
            ("Self-Atlas OOD", ood_vals, _OI_BLUE),
            ("-Linear CKA", cka_vals, _OI_ORANGE),
            ("Entropy (bidir)", ent_vals, _OI_PURPLE),
            ("-Axis-2 StructZ", ax2_vals, _OI_GREEN),
        ]
        for idx, (s_name, s_vals, s_col) in enumerate(series):
            off = (idx - 1.5) * bw
            clean_vals = [v if math.isfinite(v) else 0.0 for v in s_vals]
            bars = ax_l.bar(
                xg + off,
                clean_vals,
                width=bw,
                color=s_col,
                edgecolor="#0f172a",
                linewidth=0.5,
                label=s_name,
                zorder=3,
            )
            for bar, raw_v in zip(bars, s_vals):
                if math.isfinite(raw_v):
                    ax_l.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        raw_v + 0.015,
                        _fmt_num(raw_v, 2),
                        ha="center",
                        va="bottom",
                        fontsize=6.0,
                        fontweight="bold" if idx == 0 else "normal",
                        color=_OI_DARK,
                        rotation=90 if len(group_labels) >= 5 else 0,
                        bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                        zorder=6,
                    )

        ax_l.axhline(0.50, color=_OI_SLATE, linestyle=":", linewidth=1.2, label="Random (0.50)", zorder=2)
        min_auroc = _to_float(cfg.get("gate_min_auroc"))
        if min_auroc is not None:
            ax_l.axhline(
                min_auroc,
                color=_OI_VERMILION,
                linestyle="--",
                linewidth=1.2,
                label=f"Gate ({_fmt_num(min_auroc, 2)})",
                zorder=2,
            )

        ax_l.set_ylim(0.0, 1.18)
        ax_l.set_xticks(xg)
        ax_l.set_xticklabels(group_labels, fontsize=8.0)
        ax_l.set_ylabel("AUROC (vs eval_normal)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title("(A) Overall & Subfamily Anomaly AUROC", fontsize=10.8, fontweight="bold", pad=10)
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.6, frameon=True, facecolor="white")

    # ---- Right panel: Linear CKA vs Self-Atlas OOD Ratio Scatter ----
    has_scatter = False
    all_points: list[tuple[float, float, Mapping[str, Any], bool]] = []
    for sc in eval_normal:
        x_v = _to_float(sc.get("mean_linear_cka"))
        y_v = _to_float(sc.get("self_atlas_ood_ratio"))
        if x_v is not None and y_v is not None:
            all_points.append((x_v, y_v, sc, False))
    for fam in subfamilies:
        for sc in anom_by_family[fam]:
            x_v = _to_float(sc.get("mean_linear_cka"))
            y_v = _to_float(sc.get("self_atlas_ood_ratio"))
            if x_v is not None and y_v is not None:
                all_points.append((x_v, y_v, sc, True))

    if not all_points:
        _draw_placeholder(
            ax_r,
            "(B) Linear CKA vs Self-Atlas OOD Ratio",
            "No per-scenario CKA / Self-Atlas OOD Ratio coordinates available",
        )
    else:
        has_scatter = True
        norm_pts = [(x, y) for x, y, _, is_a in all_points if not is_a]
        if norm_pts:
            ax_r.scatter(
                [p[0] for p in norm_pts],
                [p[1] for p in norm_pts],
                s=64,
                color=_OI_BLUE,
                marker="o",
                edgecolor="#0f172a",
                linewidth=0.7,
                alpha=0.88,
                label=f"eval_normal (n={len(norm_pts)})",
                zorder=4,
            )

        for idx, fam in enumerate(subfamilies):
            f_pts = [
                (x, y)
                for x, y, sc, is_a in all_points
                if is_a and str(sc.get("family")) == fam
            ]
            if not f_pts:
                continue
            ax_r.scatter(
                [p[0] for p in f_pts],
                [p[1] for p in f_pts],
                s=80,
                color=_SERIES_COLORS[idx % len(_SERIES_COLORS)],
                marker=_SERIES_MARKERS[(idx + 1) % len(_SERIES_MARKERS)],
                edgecolor="#0f172a",
                linewidth=0.7,
                alpha=0.92,
                label=f"{_short_label(fam, 22)} (n={len(f_pts)})",
                zorder=5,
            )

        ax_r.axhline(1.0, color=_OI_VERMILION, linestyle="--", linewidth=1.2, alpha=0.85, label="OOD Ratio = 1.0", zorder=2)

        xs_all = np.array([p[0] for p in all_points], dtype=np.float64)
        ys_all = np.array([p[1] for p in all_points], dtype=np.float64)
        x_lo, x_hi = float(np.min(xs_all)), float(np.max(xs_all))
        y_lo, y_hi = float(np.min(ys_all)), float(np.max(ys_all))
        x_span = max(0.20, x_hi - x_lo)
        y_span = max(0.35, y_hi - y_lo)
        ax_r.set_xlim(max(-0.05, x_lo - 0.12 * x_span), min(1.08, x_hi + 0.12 * x_span))
        ax_r.set_ylim(max(0.0, y_lo - 0.10 * y_span), y_hi + 0.20 * y_span)

        # Dynamically select outliers to annotate (zero hardcoded scenario IDs)
        anom_pts = [(x, y, sc) for x, y, sc, is_a in all_points if is_a]
        selected_ann: list[tuple[float, float, str]] = []
        seen_ids: set[str] = set()

        # Top 2 by OOD ratio
        for x, y, sc in sorted(anom_pts, key=lambda t: t[1], reverse=True)[:2]:
            sid = str(sc.get("scenario_id") or "")
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                selected_ann.append((x, y, sid))

        # Plus highest-CKA anomaly that still exceeds OOD median/1.0 threshold (shows CKA blindness dynamically)
        high_ood_anoms = [t for t in anom_pts if t[1] >= 1.0] or anom_pts
        for x, y, sc in sorted(high_ood_anoms, key=lambda t: t[0], reverse=True)[:1]:
            sid = str(sc.get("scenario_id") or "")
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                selected_ann.append((x, y, sid))

        # Distribute offset directions cleanly to avoid label overlaps
        mid_x = 0.5 * (x_lo + x_hi)
        offset_slots = [
            (10, 14, "left"),
            (-10, 14, "right"),
            (-12, -22, "right"),
        ]
        for i, (px, py, sid) in enumerate(selected_ann):
            dx, dy, ha = offset_slots[i % len(offset_slots)]
            if px > x_lo + 0.72 * x_span:
                dx = -abs(dx) - 4
                ha = "right"
            elif px < x_lo + 0.25 * x_span:
                dx = abs(dx) + 4
                ha = "left"
            if py > y_lo + 0.85 * y_span:
                dy = -abs(dy) - 4
            ax_r.annotate(
                _short_label(sid, 30),
                (px, py),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va="center",
                fontsize=6.8,
                color=_OI_DARK,
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#ffffff",
                    "edgecolor": "#94a3b8",
                    "linewidth": 0.65,
                    "alpha": 0.93,
                },
                zorder=8,
            )

        ax_r.set_xlabel("Mean Linear CKA (across bodies)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_ylabel("Self-Atlas OOD Ratio (fit_normal reference)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title("(B) Linear CKA vs Self-Atlas OOD Ratio", fontsize=10.8, fontweight="bold", pad=10)
        ax_r.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    if has_scatter:
        best_g = _to_float(anom_sum.get("best_ghost_anomaly_auroc"))
        best_b = _to_float(anom_sum.get("best_baseline_anomaly_auroc"))
        sub_tag = (
            f"Best Ghost AUROC: {_fmt_num(best_g, 4)} vs Baseline: {_fmt_num(best_b, 4)}"
            if (best_g is not None and best_b is not None)
            else f"E17-G5: {g5_tag}"
        )
    else:
        sub_tag = f"E17-G5: {g5_tag}"

    fig.suptitle(
        f"exp17 Anomaly Detection — Subfamily AUROC & Self-Atlas OOD Space  |  {sub_tag}",
        fontsize=12.6,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Sheaf Commutator Distribution & Per-Model Comparison
# ---------------------------------------------------------------------------


def plot_sheaf_commutator_and_logic_corrupt(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot commutator norm distributions by algebra class (left) and per-body bars (right)."""
    out = _ensure_parent(out_path)
    diag = _compute_commutator_diagnostics(summary)
    groups: dict[str, list[Mapping[str, Any]]] = diag["groups"]
    cls_order: list[str] = diag["cls_order"]
    comm_sum = _as_map(summary.get("commutator_summary"))
    body_ids = [str(b) for b in _as_list(summary.get("body_ids"))]
    if not body_ids:
        seen_b: set[str] = set()
        for lst in groups.values():
            for sc in lst:
                seen_b.update(_as_map(_as_map(sc.get("commutator")).get("per_body")).keys())
        body_ids = sorted(seen_b)

    gates, _, _, _ = _get_gate_info(summary)
    g4 = _as_map(gates.get("E17-G4"))
    g4_tag = "PASS" if g4.get("passed") is True else ("FAIL" if g4.get("passed") is False else "N/A")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.17, left=0.06, right=0.98)

    # Color map dynamically assigned per class order
    class_colors: dict[str, str] = {}
    palette_cycle = (_OI_BLUE, _OI_ORANGE, _OI_VERMILION, _OI_PURPLE, _OI_GREEN)
    for i, c in enumerate(cls_order):
        class_colors[c] = palette_cycle[i % len(palette_cycle)]

    # ---- Left panel: Distribution by algebra_class ----
    if not cls_order:
        _draw_placeholder(
            ax_l,
            "(A) Sheaf Commutator Norm by Algebra Class",
            "No scenarios with commutator measurements in summary.json",
        )
    else:
        rng = np.random.default_rng(17)
        xs = np.arange(len(cls_order), dtype=np.float64)
        all_vals: list[float] = []
        for idx, cls in enumerate(cls_order):
            vals = np.array(
                [
                    _to_float(_as_map(sc.get("commutator")).get("mean_commutator_norm"), np.nan)
                    for sc in groups[cls]
                ],
                dtype=np.float64,
            )
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            all_vals.extend(vals.tolist())
            col = class_colors[cls]
            jitter = rng.uniform(-0.16, 0.16, size=vals.size)
            ax_l.scatter(
                np.full(vals.size, float(idx)) + jitter,
                vals,
                s=58,
                color=col,
                edgecolor="#0f172a",
                linewidth=0.6,
                alpha=0.85,
                zorder=4,
            )
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ax_l.errorbar(
                [float(idx)],
                [mean_v],
                yerr=[std_v],
                fmt="D",
                color=_OI_DARK,
                ecolor=_OI_DARK,
                elinewidth=1.8,
                capsize=6,
                markersize=7.5,
                zorder=6,
            )
            ax_l.text(
                float(idx),
                mean_v + std_v + max(0.08, (max(all_vals) if all_vals else 1.0) * 0.04),
                f"μ={_fmt_num(mean_v, 3)}\nσ={_fmt_num(std_v, 3)}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=_OI_DARK,
            )

        y_hi = max(all_vals, default=1.0)
        y_lo = min(all_vals, default=0.0)
        span = max(0.5, y_hi - y_lo)
        ax_l.set_ylim(max(0.0, y_lo - 0.12 * span), y_hi + 0.34 * span)

        box_lines: list[str] = []
        nc_auc = diag["noncomm_vs_comm_auroc"]
        ev_auc = diag["eval_noncomm_vs_comm_auroc"]
        if nc_auc is not None:
            line = f"NonComm vs Comm AUROC = {_fmt_num(nc_auc, 4)} (E17-G4: {g4_tag})"
            if ev_auc is not None:
                line += f"\nEval-only AUROC = {_fmt_num(ev_auc, 4)}"
            box_lines.append(line)
        for ext_cls, ext_auc in diag["extra_class_aurocs"].items():
            if ext_auc is not None:
                box_lines.append(f"{ext_cls} vs normal AUROC = {_fmt_num(ext_auc, 4)} (exploratory)")

        if box_lines:
            ax_l.text(
                0.03,
                0.97,
                "\n".join(box_lines),
                transform=ax_l.transAxes,
                ha="left",
                va="top",
                fontsize=7.6,
                color=_OI_DARK,
                bbox={
                    "boxstyle": "round,pad=0.36",
                    "facecolor": "#fff7ed" if g4.get("passed") is False else "#f0fdf4",
                    "edgecolor": _OI_VERMILION if g4.get("passed") is False else _OI_GREEN,
                    "linewidth": 0.9,
                    "alpha": 0.95,
                },
                zorder=7,
            )

        ax_l.set_xticks(xs)
        ax_l.set_xticklabels(
            [f"{_short_label(c, 18)}\n(n={len(groups[c])})" for c in cls_order],
            fontsize=8.8,
            fontweight="bold",
        )
        ax_l.set_ylabel("Mean Sheaf Commutator Norm", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title("(A) Commutator Norm Distribution by Algebra Class", fontsize=10.8, fontweight="bold", pad=10)
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)

    # ---- Right panel: Per-Body Mean Commutator Norm ----
    if not cls_order or not body_ids:
        _draw_placeholder(
            ax_r,
            "(B) Per-Model Mean Commutator Norm",
            "Per-body commutator breakdown not available",
        )
    else:
        xb = np.arange(len(body_ids), dtype=np.float64)
        n_cls = len(cls_order)
        bw = min(0.26, 0.78 / max(1, n_cls))
        all_b_vals: list[float] = []

        for ci, cls in enumerate(cls_order):
            means: list[float] = []
            for bid in body_ids:
                bvals: list[float] = []
                for sc in groups[cls]:
                    pb = _as_map(_as_map(sc.get("commutator")).get("per_body"))
                    bv = _to_float(_as_map(pb.get(bid)).get("commutator_norm"))
                    if bv is not None:
                        bvals.append(bv)
                means.append(float(np.mean(bvals)) if bvals else 0.0)
            all_b_vals.extend(means)
            off = (ci - (n_cls - 1) / 2.0) * bw
            bars = ax_r.bar(
                xb + off,
                means,
                width=bw,
                color=class_colors[cls],
                edgecolor="#0f172a",
                linewidth=0.55,
                label=_short_label(cls, 20),
                zorder=3,
            )
            for bar, v in zip(bars, means):
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(v, 0.0) + max(0.06, max(all_b_vals, default=1.0) * 0.018),
                    _fmt_num(v, 2),
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color=_OI_DARK,
                )

        # Baseline summary box from commutator_summary
        all_split = _as_map(comm_sum.get("all_state_split"))
        b_ent = _to_float(all_split.get("baseline_output_entropy_auroc"))
        b_cka = _to_float(all_split.get("baseline_linear_cka_auroc"))
        b_best = _to_float(comm_sum.get("best_baseline_auroc"))
        blines: list[str] = []
        if b_best is not None:
            blines.append(f"Best Baseline AUROC: {_fmt_num(b_best, 4)}")
        if b_ent is not None:
            blines.append(f"Entropy AUROC: {_fmt_num(b_ent, 4)}")
        if b_cka is not None:
            blines.append(f"Linear CKA AUROC: {_fmt_num(b_cka, 4)}")
        if blines:
            ax_r.text(
                0.98,
                0.97,
                "\n".join(blines),
                transform=ax_r.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=_OI_DARK,
                bbox={
                    "boxstyle": "round,pad=0.34",
                    "facecolor": "#f8fafc",
                    "edgecolor": "#94a3b8",
                    "linewidth": 0.85,
                    "alpha": 0.95,
                },
                zorder=7,
            )

        ax_r.set_ylim(0.0, max(all_b_vals, default=1.0) * 1.32 + 0.25)
        ax_r.set_xticks(xb)
        ax_r.set_xticklabels([_short_label(b, 20) for b in body_ids], fontsize=8.8, fontweight="bold")
        ax_r.set_ylabel("Mean Commutator Norm per Model", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title("(B) Per-Model Commutator Norm by Algebra Class", fontsize=10.8, fontweight="bold", pad=10)
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        f"exp17 Action-Typed Sheaf Commutator Diagnostics  |  E17-G4: {g4_tag}",
        fontsize=12.6,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Model Telemetry, Gates Summary, Family StructZ & 6W Atlas Profile
# ---------------------------------------------------------------------------


def plot_model_telemetry_gates_and_6w_profile(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Render 2x2 dashboard: model telemetry, E17 gates, family struct_z, and 6W Atlas profile."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    ext = _as_map(summary.get("extraction_metadata"))
    per_sc = _as_map(summary.get("per_scenario"))
    aux6 = _as_map(summary.get("auxiliary_6w_atlas"))
    gates, verdict, n_pass, n_tot = _get_gate_info(summary)

    body_ids = [str(b) for b in _as_list(summary.get("body_ids"))]
    if not body_ids:
        cand_keys = set(_as_map(ext.get("per_model_accuracy")).keys())
        cand_keys.update(_as_map(ext.get("per_model_vocab_accuracy")).keys())
        cand_keys.update(_as_map(ext.get("single_token_target_rates")).keys())
        body_ids = sorted(cand_keys)

    fig = plt.figure(figsize=(15.8, 9.4), dpi=300)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28, top=0.89, bottom=0.08, left=0.07, right=0.97)
    ax_tel = fig.add_subplot(gs[0, 0])
    ax_gate = fig.add_subplot(gs[1, 0])
    ax_sz = fig.add_subplot(gs[0, 1])
    ax_6w = fig.add_subplot(gs[1, 1])

    # ---- Top-Left: Model Telemetry ----
    cand_acc = _as_map(ext.get("per_model_accuracy"))
    vocab_acc = _as_map(ext.get("per_model_vocab_accuracy"))
    tok_rate = _as_map(ext.get("single_token_target_rates"))
    ent_map = _as_map(ext.get("per_model_entropy"))

    if not body_ids or not any((cand_acc, vocab_acc, tok_rate)):
        _draw_placeholder(
            ax_tel,
            "(A) Extraction Telemetry by Model",
            "No extraction_metadata telemetry available",
        )
    else:
        xm = np.arange(len(body_ids), dtype=np.float64)
        bw = 0.25
        v_cand = [_to_float(cand_acc.get(b), 0.0) or 0.0 for b in body_ids]
        v_vocab = [_to_float(vocab_acc.get(b), 0.0) or 0.0 for b in body_ids]
        v_tok = [_to_float(tok_rate.get(b), 0.0) or 0.0 for b in body_ids]
        v_ent = [_to_float(ent_map.get(b)) for b in body_ids]

        b1 = ax_tel.bar(xm - bw, v_cand, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.5, label="CandAcc", zorder=3)
        b2 = ax_tel.bar(xm, v_vocab, width=bw, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.5, label="VocabAcc", zorder=3)
        b3 = ax_tel.bar(xm + bw, v_tok, width=bw, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.5, label="1TokRate", zorder=3)

        for bar, val in zip(b1, v_cand):
            ax_tel.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, _fmt_num(val, 2), ha="center", va="bottom", fontsize=6.8, color=_OI_DARK)
        for bar, val in zip(b2, v_vocab):
            ax_tel.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, _fmt_num(val, 2), ha="center", va="bottom", fontsize=6.8, color="#334155")
        for bar, val in zip(b3, v_tok):
            ax_tel.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, _fmt_num(val, 2), ha="center", va="bottom", fontsize=6.8, color="#065f46")

        # Display Entropy cleanly as small label beneath tick (zero overlap with bars)
        x_tick_labels: list[str] = []
        for bid, ev in zip(body_ids, v_ent):
            if ev is not None:
                x_tick_labels.append(f"{_short_label(bid, 18)}\n(H={_fmt_num(ev, 2)})")
            else:
                x_tick_labels.append(_short_label(bid, 18))

        ax_tel.set_ylim(0.0, 1.18)
        ax_tel.set_xticks(xm)
        ax_tel.set_xticklabels(x_tick_labels, fontsize=8.0, fontweight="bold")
        ax_tel.set_ylabel("Rate / Accuracy", fontsize=9.2, fontweight="bold", labelpad=6)
        l0_mode = str(ext.get("layer0_extraction_mode") or "N/A")
        dtype_req = str(ext.get("storage_dtype_requested") or "N/A")
        ax_tel.set_title(f"(A) Model Telemetry ({l0_mode}, {dtype_req})", fontsize=10.3, fontweight="bold", pad=10)
        ax_tel.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_tel.spines["top"].set_visible(False)
        ax_tel.spines["right"].set_visible(False)
        ax_tel.legend(loc="upper left", ncol=3, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Bottom-Left: Pre-registered Gates Status Panel ----
    ax_gate.set_title(
        f"(C) Pre-Registered Gate Evaluation  |  {verdict} ({n_pass}/{n_tot})",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
        color=_OI_DARK,
    )
    ax_gate.set_xlim(0.0, 1.0)
    ax_gate.set_ylim(0.0, 1.0)
    ax_gate.axis("off")

    if not gates:
        ax_gate.text(
            0.5,
            0.5,
            "No gate_evaluation entries available",
            ha="center",
            va="center",
            fontsize=9.2,
            color="#475569",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
    else:
        g_keys = sorted(gates.keys())
        n_g = len(g_keys)
        row_h = min(0.17, 0.88 / max(1, n_g))
        y_start = 0.93
        for idx, gk in enumerate(g_keys):
            ge = _as_map(gates[gk])
            passed = ge.get("passed")
            y_top = y_start - idx * (row_h + 0.018)
            y_bot = y_top - row_h
            bg = "#f0fdf4" if passed is True else ("#fef2f2" if passed is False else "#f8fafc")
            ec = _OI_GREEN if passed is True else (_OI_VERMILION if passed is False else "#94a3b8")
            badge_bg = _OI_GREEN if passed is True else (_OI_VERMILION if passed is False else _OI_SLATE)
            badge_txt = "PASS" if passed is True else ("FAIL" if passed is False else "N/A")

            rect = mpatches.FancyBboxPatch(
                (0.01, y_bot),
                0.98,
                row_h,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor=bg,
                edgecolor=ec,
                linewidth=0.9,
            )
            ax_gate.add_patch(rect)

            b_rect = mpatches.FancyBboxPatch(
                (0.025, y_bot + row_h * 0.24),
                0.09,
                row_h * 0.52,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                facecolor=badge_bg,
                edgecolor="none",
            )
            ax_gate.add_patch(b_rect)
            ax_gate.text(0.07, y_bot + row_h * 0.5, badge_txt, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
            ax_gate.text(0.135, y_bot + row_h * 0.66, str(gk), ha="left", va="center", fontsize=8.0, fontweight="bold", color=_OI_DARK)
            gname = _short_label(str(ge.get("name") or ""), 52)
            ax_gate.text(0.255, y_bot + row_h * 0.66, gname, ha="left", va="center", fontsize=7.0, color="#334155")
            obs_str = _extract_observed_short(ge)
            # Soft-wrap long observed strings cleanly across up to 2 lines instead of truncating early
            if len(obs_str) > 84:
                split_at = obs_str.rfind(", ", 0, 84)
                if split_at == -1:
                    split_at = 84
                line1 = obs_str[:split_at]
                line2 = _short_label(obs_str[split_at + 2 :], 84)
                obs_display = f"{line1}\n{line2}"
                obs_y = y_bot + row_h * 0.25
                obs_fs = 5.4
            else:
                obs_display = obs_str
                obs_y = y_bot + row_h * 0.28
                obs_fs = 5.8
            ax_gate.text(0.135, obs_y, obs_display, ha="left", va="center", fontsize=obs_fs, color="#475569", family="monospace")

    # ---- Top-Right: Family Axis-2 struct_z Horizontal Bars ----
    fam_sz: dict[str, list[float]] = {}
    for raw in per_sc.values():
        sc = _as_map(raw)
        sv = _to_float(sc.get("axis2_struct_z"))
        if sv is not None:
            fam = str(sc.get("family") or "unknown")
            fam_sz.setdefault(fam, []).append(sv)

    if not fam_sz:
        _draw_placeholder(
            ax_sz,
            "(B) Mean Axis-2 StructZ by Family",
            "No axis2_struct_z values available in per_scenario",
        )
    else:
        fam_means = sorted(
            ((fam, float(np.mean(vals)), len(vals)) for fam, vals in fam_sz.items()),
            key=lambda t: t[1],
        )
        yf = np.arange(len(fam_means), dtype=np.float64)
        vals = [t[1] for t in fam_means]
        lbls = [f"{_short_label(t[0], 22)} (n={t[2]})" for t in fam_means]
        colors = [_OI_VERMILION if t[0].startswith("anom_") else _OI_BLUE for t in fam_means]

        bars = ax_sz.barh(yf, vals, height=0.62, color=colors, edgecolor="#0f172a", linewidth=0.5, zorder=3)
        x_max = max(vals + [3.5])
        for bar, v in zip(bars, vals):
            ax_sz.text(
                max(v, 0.0) + max(0.15, x_max * 0.018),
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(v, 2),
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=_OI_DARK,
            )

        min_sz = _to_float(cfg.get("gate_min_struct_z"))
        if min_sz is not None:
            ax_sz.axvline(min_sz, color=_OI_GREEN, linestyle="--", linewidth=1.3, label=f"Gate ({_fmt_num(min_sz, 1)})", zorder=4)
            ax_sz.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

        ax_sz.set_xlim(0.0, x_max * 1.18 + 0.5)
        ax_sz.set_yticks(yf)
        ax_sz.set_yticklabels(lbls, fontsize=7.8)
        ax_sz.set_xlabel("Mean Axis-2 Intrinsic StructZ", fontsize=9.2, fontweight="bold", labelpad=6)
        ax_sz.set_title("(B) Axis-2 StructZ by Scenario Family", fontsize=10.3, fontweight="bold", pad=10)
        ax_sz.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_sz.spines["top"].set_visible(False)
        ax_sz.spines["right"].set_visible(False)

    # ---- Bottom-Right: Auxiliary 6W Atlas Profile ----
    is_loaded = bool(aux6.get("loaded"))
    mean_by_split = _as_map(aux6.get("mean_ood_ratio_by_split"))
    cluster_counts = _as_map(aux6.get("closest_cluster_counts"))

    if not is_loaded or not mean_by_split:
        _draw_placeholder(
            ax_6w,
            "(D) Auxiliary 6W Atlas OOD Profile",
            "Auxiliary 6W Atlas profile not loaded",
        )
    else:
        splits = list(mean_by_split.keys())
        xs6 = np.arange(len(splits), dtype=np.float64)
        vals6 = [_to_float(mean_by_split[s], 0.0) or 0.0 for s in splits]
        bars6 = ax_6w.bar(
            xs6,
            vals6,
            width=0.52,
            color=_OI_PURPLE,
            edgecolor="#0f172a",
            linewidth=0.6,
            zorder=3,
        )
        y6_max = max(vals6 + [1.2])
        for bar, v in zip(bars6, vals6):
            ax_6w.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(v, 0.0) + max(0.03, y6_max * 0.025),
                _fmt_num(v, 3),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=_OI_DARK,
            )

        ax_6w.axhline(1.0, color=_OI_VERMILION, linestyle="--", linewidth=1.1, alpha=0.85, label="OOD Ratio = 1.0", zorder=2)

        if cluster_counts:
            cc_items = [f"{k}: {int(v)}" for k, v in sorted(cluster_counts.items(), key=lambda t: (-float(t[1]), str(t[0])))]
            ax_6w.text(
                0.98,
                0.96,
                "Closest 6W Clusters:\n" + "\n".join(cc_items[:5]),
                transform=ax_6w.transAxes,
                ha="right",
                va="top",
                fontsize=7.1,
                color=_OI_DARK,
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "#faf5ff",
                    "edgecolor": _OI_PURPLE,
                    "linewidth": 0.85,
                    "alpha": 0.95,
                },
                zorder=6,
            )

        ax_6w.set_ylim(0.0, y6_max * 1.32 + 0.15)
        ax_6w.set_xticks(xs6)
        ax_6w.set_xticklabels([_short_label(s, 16) for s in splits], fontsize=8.4, fontweight="bold")
        ax_6w.set_ylabel("Mean 6W Atlas OOD Ratio", fontsize=9.2, fontweight="bold", labelpad=6)
        ax_6w.set_title("(D) Auxiliary 6W Atlas Profile (Reference Only)", fontsize=10.3, fontweight="bold", pad=10)
        ax_6w.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_6w.spines["top"].set_visible(False)
        ax_6w.spines["right"].set_visible(False)
        ax_6w.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        f"exp17 LLM Microscope — Model Telemetry, Gates, Axis-2 StructZ & 6W Profile  |  {verdict} ({n_pass}/{n_tot})",
        fontsize=12.6,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Dynamic Honest Caveats & Standalone HTML Report
# ---------------------------------------------------------------------------


def _build_dynamic_caveats(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    caveats: list[tuple[str, str]] = []
    gates, verdict, n_pass, n_tot = _get_gate_info(summary)
    failed = [gk for gk in sorted(gates.keys()) if _as_map(gates[gk]).get("passed") is False]
    if failed:
        for gk in failed:
            ge = _as_map(gates[gk])
            obs = _extract_observed_short(ge)
            crit = str(ge.get("criterion") or "")
            caveats.append(
                (
                    f"Gate {gk} FAIL ({ge.get('name', 'unnamed')})",
                    f"Observed: <code>{html.escape(obs)}</code>. Criterion: {html.escape(crit)}.",
                )
            )
    elif n_tot > 0:
        caveats.append(
            (
                f"Gate Verdict: {verdict} ({n_pass}/{n_tot})",
                "All recorded pre-registered gates passed in this summary.json.",
            )
        )

    aux6 = _as_map(summary.get("auxiliary_6w_atlas"))
    if aux6.get("loaded") is True:
        cc = _as_map(aux6.get("closest_cluster_counts"))
        by_sp = _as_map(aux6.get("mean_ood_ratio_by_split"))
        sp_txt = ", ".join(f"{html.escape(str(k))}={_fmt_num(v, 3)}" for k, v in sorted(by_sp.items()))
        cc_txt = ", ".join(f"{html.escape(str(k))}: {int(v)}" for k, v in sorted(cc.items()))
        caveats.append(
            (
                "Auxiliary 6W Atlas Profile (Reference Only)",
                f"Mean OOD ratios by split: {sp_txt or 'N/A'}. Closest clusters: {cc_txt or 'N/A'}. "
                "This detector is logged strictly as an auxiliary profile, not as a Go/No-Go gate.",
            )
        )
    else:
        caveats.append(
            (
                "Auxiliary 6W Atlas Not Loaded",
                "This summary.json was generated without loading an external 6W Atlas detector.",
            )
        )

    return caveats


def render_exp17_llm_microscope_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    out_path: str | Path,
) -> Path:
    """Render standalone base64-embedded HTML report strictly from ``summary.json``."""
    out = _ensure_parent(out_path)
    gates, verdict, n_pass, n_tot = _get_gate_info(summary)
    ext = _as_map(summary.get("extraction_metadata"))
    anom_sum = _as_map(summary.get("anomaly_summary"))
    comm_sum = _as_map(summary.get("commutator_summary"))
    ofat = _as_map(summary.get("ofat_preprocess_comparison"))
    ofat_conds = _as_map(ofat.get("conditions"))
    aux6 = _as_map(summary.get("auxiliary_6w_atlas"))
    per_sc = _as_map(summary.get("per_scenario"))
    depth_map, _ = _extract_depth_map(summary)
    selected_depth = _to_float(summary.get("selected_depth_pct"))
    body_ids = [str(b) for b in _as_list(summary.get("body_ids"))]
    body_families = _as_map(summary.get("body_families"))

    sel_row: Mapping[str, Any] = {}
    if selected_depth is not None:
        for dp, d in _sorted_depth_rows(depth_map):
            if abs(dp - selected_depth) < 1e-6:
                sel_row = d
                break

    kpi_cards = [
        (
            "Overall Gate",
            _verdict_badge_html(verdict),
            f"{n_pass}/{n_tot} gates passed",
        ),
        (
            "Selected Depth",
            f"{_fmt_num(selected_depth, 0)}%" if selected_depth is not None else "N/A",
            f"CtrlCAL {_fmt_num(sel_row.get('mean_surface_controlled_cal'), 4)} | CrossFam {_fmt_num(sel_row.get('cross_family_surface_controlled_cal'), 4)}",
        ),
        (
            "Self-Atlas AUROC",
            _fmt_num(anom_sum.get("self_atlas_ood_ratio_auroc"), 4),
            f"vs CKA {_fmt_num(anom_sum.get('baseline_neg_linear_cka_auroc'), 4)} | Ent {_fmt_num(anom_sum.get('baseline_bidir_output_entropy_auroc'), 4)}",
        ),
        (
            "Commutator AUROC",
            _fmt_num(comm_sum.get("commutator_norm_auroc"), 4),
            f"Eval-only {_fmt_num(comm_sum.get('eval_commutator_norm_auroc'), 4)} | Baseline {_fmt_num(comm_sum.get('best_baseline_auroc'), 4)}",
        ),
        (
            "Layer-0 / Storage",
            html.escape(str(ext.get("layer0_extraction_mode") or "N/A")),
            f"dtype={html.escape(str(ext.get('storage_dtype_requested') or 'N/A'))} | mode={html.escape(str(summary.get('mode') or 'N/A'))}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    gate_rows: list[str] = []
    for gk in sorted(gates.keys()):
        ge = _as_map(gates[gk])
        gate_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(gk))}</strong></td>"
            f"<td>{html.escape(str(ge.get('name') or 'N/A'))}</td>"
            f"<td>{_gate_badge_html(ge.get('passed'))}</td>"
            f"<td><code>{html.escape(_extract_observed_short(ge))}</code></td>"
            f"<td>{html.escape(str(ge.get('criterion') or 'N/A'))}</td>"
            "</tr>"
        )

    cand_acc = _as_map(ext.get("per_model_accuracy"))
    vocab_acc = _as_map(ext.get("per_model_vocab_accuracy"))
    tok_rate = _as_map(ext.get("single_token_target_rates"))
    coll_rate = _as_map(ext.get("candidate_collision_rates"))
    ent_map = _as_map(ext.get("per_model_entropy"))
    all_fin = _as_map(ext.get("all_finite_by_body"))
    model_rows: list[str] = []
    for bid in body_ids:
        model_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{html.escape(str(body_families.get(bid) or 'N/A'))}</td>"
            f"<td>{_fmt_num(cand_acc.get(bid), 4)}</td>"
            f"<td>{_fmt_num(vocab_acc.get(bid), 4)}</td>"
            f"<td>{_fmt_num(tok_rate.get(bid), 4)}</td>"
            f"<td>{_fmt_num(coll_rate.get(bid), 5)}</td>"
            f"<td>{_fmt_num(ent_map.get(bid), 4)}</td>"
            f"<td>{_fmt(all_fin.get(bid))}</td>"
            "</tr>"
        )

    fam_stats: dict[str, dict[str, list[float]]] = {}
    for raw in per_sc.values():
        sc = _as_map(raw)
        fam = str(sc.get("family") or "unknown")
        bucket = fam_stats.setdefault(
            fam, {"ctrl": [], "raw": [], "sz": [], "ood": [], "cka": [], "ent": []}
        )
        for key, field in (
            ("ctrl", "surface_controlled_cal"),
            ("raw", "raw_cal"),
            ("sz", "axis2_struct_z"),
            ("ood", "self_atlas_ood_ratio"),
            ("cka", "mean_linear_cka"),
            ("ent", "mean_output_entropy"),
        ):
            fv = _to_float(sc.get(field))
            if fv is not None:
                bucket[key].append(fv)

    def _mean_fmt(xs: list[float], digits: int = 4) -> str:
        return _fmt_num(float(np.mean(xs)), digits) if xs else "N/A"

    fam_rows: list[str] = []
    for fam in sorted(fam_stats.keys()):
        b = fam_stats[fam]
        n_fam = max((len(v) for v in b.values()), default=0)
        fam_rows.append(
            "<tr>"
            f"<td><code>{html.escape(fam)}</code></td>"
            f"<td>{n_fam}</td>"
            f"<td>{_mean_fmt(b['raw'])}</td>"
            f"<td>{_mean_fmt(b['ctrl'])}</td>"
            f"<td>{_mean_fmt(b['sz'], 2)}</td>"
            f"<td>{_mean_fmt(b['ood'])}</td>"
            f"<td>{_mean_fmt(b['cka'])}</td>"
            f"<td>{_mean_fmt(b['ent'])}</td>"
            "</tr>"
        )

    ofat_rows: list[str] = []
    for cname, cdata_raw in ofat_conds.items():
        cd = _as_map(cdata_raw)
        ofat_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(cname))}</code></td>"
            f"<td>{_fmt(cd.get('apply_layer0_mask'))}</td>"
            f"<td>{_fmt_num(cd.get('mean_raw_cal'), 4)}</td>"
            f"<td>{_fmt_num(cd.get('mean_surface_controlled_cal'), 4)}</td>"
            f"<td>{_fmt_num(cd.get('mean_novel_edge_retention_ratio'), 4)}</td>"
            f"<td>{_fmt_num(cd.get('mean_controlled_p_value'), 5)}</td>"
            f"<td>{_fmt_num(cd.get('mean_linear_cka'), 4)}</td>"
            "</tr>"
        )

    aux6_section = ""
    if aux6.get("loaded") is True:
        by_sp = _as_map(aux6.get("mean_ood_ratio_by_split"))
        cc = _as_map(aux6.get("closest_cluster_counts"))
        sp_rows = "".join(
            f"<tr><td><code>{html.escape(str(k))}</code></td><td>{_fmt_num(v, 4)}</td></tr>"
            for k, v in sorted(by_sp.items())
        )
        cc_rows = "".join(
            f"<tr><td><code>{html.escape(str(k))}</code></td><td>{int(v)}</td></tr>"
            for k, v in sorted(cc.items(), key=lambda t: (-float(t[1]), str(t[0])))
        )
        aux6_section = (
            '<section class="card">'
            "<h2>Auxiliary 6W Atlas Profile (Reference Only)</h2>"
            '<div class="two-col">'
            '<div class="table-wrap"><table><thead><tr><th>Split</th><th>Mean 6W OOD Ratio</th></tr></thead>'
            f"<tbody>{sp_rows or '<tr><td colspan=2>N/A</td></tr>'}</tbody></table></div>"
            '<div class="table-wrap"><table><thead><tr><th>Closest 6W Cluster</th><th>Count</th></tr></thead>'
            f"<tbody>{cc_rows or '<tr><td colspan=2>N/A</td></tr>'}</tbody></table></div>"
            "</div></section>"
        )

    caveats = _build_dynamic_caveats(summary)
    caveats_lis = "".join(f"<li><strong>{html.escape(h)}:</strong> {body}</li>" for h, body in caveats)
    caveats_section = (
        '<section class="card warn-card">'
        "<h2>Honest Caveats &amp; Boundary Audit</h2>"
        f'<ul class="findings">{caveats_lis}</ul></section>'
    )

    fig_specs = [
        ("01_depth_trajectory_and_ofat", "Figure 1 — Depth-Step Consensus Trajectory & OFAT Preprocessing Comparison"),
        ("02_anomaly_subfamily_and_self_atlas", "Figure 2 — Overall & Subfamily Anomaly AUROC & Self-Atlas OOD Space"),
        ("03_sheaf_commutator_and_logic_corrupt", "Figure 3 — Action-Typed Sheaf Commutator Norm & Per-Model Diagnostics"),
        ("04_model_telemetry_gates_and_6w_profile", "Figure 4 — Model Telemetry, Gate Evaluation, Axis-2 StructZ & 6W Atlas Profile"),
    ]
    fig_blocks: list[str] = []
    for key, caption in fig_specs:
        raw_p = image_paths.get(key)
        if raw_p is None:
            continue
        p = Path(raw_p)
        if not p.is_file():
            continue
        b64 = _encode_png_base64(p)
        fig_blocks.append(
            f'<section class="card"><h2>{html.escape(caption)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" /></section>'
        )

    schema_ver = html.escape(str(summary.get("schema_version") or "legacy/minimal"))
    sig_short = html.escape(str(summary.get("config_signature") or "N/A")[:16])
    runtime_s = _fmt_num(summary.get("runtime_sec"), 2)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — exp17 LLM Microscope Report</title>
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
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #e2e8f0; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #172033; }}
  code {{ color: #7dd3fc; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #14532d; color: #86efac; border: 1px solid #22c55e; }}
  .badge.fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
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
    <h1>Project Ghost — R-6a (exp17) Real Small OSS LLM Microscope Report</h1>
    <div class="meta">Schema: {schema_ver} | Config Signature: {sig_short} | Stage 2 Runtime: {runtime_s} s | Scenarios: {len(per_sc)}</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Pre-Registered Gate Summary (E17-G1..G5)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Gate</th><th>Name</th><th>Status</th><th>Observed</th><th>Criterion</th></tr></thead>
      <tbody>{"".join(gate_rows) or '<tr><td colspan="5">No gate_evaluation data present.</td></tr>'}</tbody>
    </table></div>
  </section>

  {caveats_section}

  {"".join(fig_blocks)}

  <section class="card">
    <h2>Model Extraction Telemetry</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Body ID</th><th>Family</th><th>CandAcc</th><th>VocabAcc</th><th>1TokRate</th><th>Collision</th><th>Entropy</th><th>All Finite</th></tr></thead>
      <tbody>{"".join(model_rows) or '<tr><td colspan="8">No model telemetry present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Per-Family Representation Summary</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Family</th><th>n</th><th>Mean RawCAL</th><th>Mean CtrlCAL</th><th>Mean StructZ</th><th>Mean Self-Atlas OOD</th><th>Mean Linear CKA</th><th>Mean Entropy</th></tr></thead>
      <tbody>{"".join(fam_rows) or '<tr><td colspan="8">No per_scenario records present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>OFAT Preprocessing &amp; Layer-0 Mask Ablation</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Condition</th><th>Mask</th><th>RawCAL</th><th>CtrlCAL</th><th>Ret Ratio</th><th>p-value</th><th>Linear CKA</th></tr></thead>
      <tbody>{"".join(ofat_rows) or '<tr><td colspan="7">OFAT preprocessing comparison not included.</td></tr>'}</tbody>
    </table></div>
  </section>

  {aux6_section}
</div>
</body>
</html>
"""
    html_doc = _clean_text_zero(html_doc)
    out.write_text(html_doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Bundle renderer & CLI
# ---------------------------------------------------------------------------


def render_all_exp17_llm_microscope_artifacts(
    summary_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Read ``summary_path`` (strictly read-only) and emit 4 PNGs plus ``report.html``."""
    s_path = Path(summary_path)
    if not s_path.is_file():
        raise FileNotFoundError(f"summary.json not found: {s_path}")
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError(f"summary.json root must be a JSON object, got {type(summary).__name__}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    image_paths: dict[str, Path] = {
        "01_depth_trajectory_and_ofat": plot_depth_trajectory_and_ofat(
            summary, target_dir / "01_depth_trajectory_and_ofat.png"
        ),
        "02_anomaly_subfamily_and_self_atlas": plot_anomaly_subfamily_and_self_atlas(
            summary, target_dir / "02_anomaly_subfamily_and_self_atlas.png"
        ),
        "03_sheaf_commutator_and_logic_corrupt": plot_sheaf_commutator_and_logic_corrupt(
            summary, target_dir / "03_sheaf_commutator_and_logic_corrupt.png"
        ),
        "04_model_telemetry_gates_and_6w_profile": plot_model_telemetry_gates_and_6w_profile(
            summary, target_dir / "04_model_telemetry_gates_and_6w_profile.png"
        ),
    }
    report_path = render_exp17_llm_microscope_html_report(
        summary, image_paths, target_dir / "report.html"
    )
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp17 summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_path",
        type=Path,
        required=True,
        help="Path to existing exp17 summary.json (read-only).",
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
        help="Explicit read-only rendering flag (never modifies summary.json or activation shards).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only exp17 LLM Microscope visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_exp17_llm_microscope_artifacts(args.summary_path, args.out_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_anomaly_subfamily_and_self_atlas",
    "plot_depth_trajectory_and_ofat",
    "plot_model_telemetry_gates_and_6w_profile",
    "plot_sheaf_commutator_and_logic_corrupt",
    "render_all_exp17_llm_microscope_artifacts",
    "render_exp17_llm_microscope_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
