"""Batch R2-C Maze OOD & 4-World Weight Diffusion visualization & HTML report.

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic and serialization-safe
(INV-1 / P-6: ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, or ``torch``,
ZERO bare ``assert`` statements, and 100% dynamic data binding from ``summary.json``).
Supports both full ``exp10_maze_ood_and_4world`` summaries and minimal/legacy payloads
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
_OI_SLATE = "#64748b"
_OI_DARK = "#1e293b"
_OI_YELLOW = "#F0E442"

_WORLD_ORDER: tuple[str, ...] = ("pendulum", "lorenz", "modular", "maze")
_WORLD_DISPLAY: dict[str, str] = {
    "pendulum": "Pendulum",
    "lorenz": "Lorenz",
    "modular": "Modular",
    "maze": "Maze (Unseen)",
}
_WORLD_COLORS: dict[str, str] = {
    "pendulum": _OI_BLUE,
    "lorenz": _OI_VERMILION,
    "modular": _OI_GREEN,
    "maze": _OI_PURPLE,
}
_COND_ORDER: tuple[tuple[str, str], ...] = (
    ("random_init", "Random\nInit"),
    ("matched", "Matched\n(0-Grad)"),
    ("swapped", "Swapped\nCond"),
    ("rewired_deg", "Rewired\n(Deg)"),
    ("rewired_er", "Rewired\n(ER)"),
    ("supervised_oracle", "Oracle"),
)
_WD_COND_KEYS: tuple[str, ...] = ("matched", "swapped", "rewired_deg", "rewired_er")
_WD_COND_LABELS: dict[str, str] = {
    "matched": "Matched",
    "swapped": "Swapped",
    "rewired_deg": "Rewired Deg",
    "rewired_er": "Rewired ER",
}
_WD_COND_COLORS: dict[str, str] = {
    "matched": _OI_BLUE,
    "swapped": _OI_VERMILION,
    "rewired_deg": _OI_ORANGE,
    "rewired_er": _OI_PURPLE,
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
    return fv if math.isfinite(fv) else default


def _extract_stat(entry: Any, default: float = 0.0) -> tuple[float, float]:
    """Return ``(mean, std)`` from either a summary dict or raw scalar."""
    if isinstance(entry, Mapping):
        m_val = _to_float(entry.get("mean"), default)
        s_val = _to_float(entry.get("std"), 0.0)
        return (default if m_val is None else m_val, 0.0 if s_val is None else s_val)
    fv = _to_float(entry, default)
    return (default if fv is None else fv, 0.0)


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


def _parse_regime_braid(key: str) -> float | None:
    text = str(key)
    if text.startswith("braid_"):
        return _to_float(text[len("braid_") :], None)
    return _to_float(text, None)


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


def _primary_probe_metric(conds: Mapping[str, Any]) -> tuple[str, str]:
    """Select primary trunk-latent probe metric key and display label dynamically."""
    sample = _as_map(conds.get("matched")) or (
        _as_map(next(iter(conds.values()))) if conds else {}
    )
    if "frozen_probe_accuracy" in sample and "frozen_probe_r2" not in sample:
        return "frozen_probe_accuracy", "Frozen Probe Accuracy"
    return "frozen_probe_r2", "Frozen Probe R2"


def _world_wd_gate_badge(summary: Mapping[str, Any], wname: str) -> str:
    gates = _as_map(summary.get("gates"))
    g5_det = _as_map(gates.get("R2-G5_details"))
    pw = _as_map(g5_det.get("per_world_matched_beats_controls"))
    if wname in pw and isinstance(pw[wname], bool):
        return " [PASS]" if pw[wname] else " [MISS]"
    return ""


def _build_dynamic_caveats(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Generate scientific caveats dynamically strictly from ``summary`` values."""
    caveats: list[tuple[str, str]] = []

    # 1. 2D SVD variance ratio
    wd = _as_map(summary.get("four_world_wd"))
    svd_ceil = _as_map(wd.get("svd_reconstruction_ceiling"))
    svd_var = _as_map(svd_ceil.get("svd_variance_ratios"))
    cum2d = _to_float(svd_var.get("cumulative_2d"))
    by_dim = _as_map(svd_var.get("by_dim"))
    d24_vr = _to_float(by_dim.get("24"))
    if cum2d is not None:
        detail = f"2D SVD explains {_fmt_num(cum2d * 100.0, 2)}% of aligned trunk weight variance"
        if d24_vr is not None:
            detail += f" (24D latent space: {_fmt_num(d24_vr * 100.0, 2)}%)"
        detail += ". Low 2D projections compress substantial multi-domain variation."
        caveats.append(("2D SVD Variance Ceiling", detail))

    # 2. Frozen reference output head dependency
    causal = _as_map(wd.get("causal_evaluation"))
    has_aux_head = False
    for w_entry in causal.values():
        conds = _as_map(_as_map(w_entry).get("conditions"))
        for c_entry in conds.values():
            cm = _as_map(c_entry)
            if "holdout_r2" in cm or "val_acc" in cm:
                has_aux_head = True
                break
        if has_aux_head:
            break
    if has_aux_head:
        caveats.append(
            (
                "Frozen Reference-Head Dependency",
                "Auxiliary holdout_r2 / val_acc metrics evaluate generated trunks through the "
                "frozen reference output head without fine-tuning. Primary causal comparisons "
                "rely on frozen_probe_r2 / frozen_probe_accuracy fit directly on trunk latents.",
            )
        )

    # 3. GT vs learned consensus phase-transition divergence
    ood3 = _as_map(summary.get("three_world_ood"))
    gt_sum = _as_map(ood3.get("maze_gt_summary"))
    gt_b, gt_r = [], []
    for k, v in sorted(gt_sum.items()):
        bv = _parse_regime_braid(k)
        rv = _to_float(_as_map(v).get("atlas_ood_ratio"))
        if bv is not None and rv is not None:
            gt_b.append(bv)
            gt_r.append(rv)
    rho_gt = _spearman_rho(gt_b, gt_r)
    pt_curve = _as_map(ood3.get("phase_transition_curve"))
    rho_learned = _to_float(pt_curve.get("spearman_rho_all_corpus"))
    if rho_gt is not None and rho_learned is not None and rho_gt < -0.5 and rho_learned > -0.5:
        b00_vals = [
            _to_float(_as_map(b.get("consensus_ghost")).get("gt_maze_cal"))
            for b in _as_list(_as_map(summary.get("maze_corpus")).get("corpus_bodies"))
            if _to_float(_as_map(b).get("braid_ratio")) == 0.0
        ]
        b00_clean = [v for v in b00_vals if v is not None]
        cal_txt = (
            f" (braid=0.00 consensus gt_maze_cal range: {_fmt_num(min(b00_clean), 3)}–{_fmt_num(max(b00_clean), 3)})"
            if b00_clean
            else ""
        )
        caveats.append(
            (
                "GT vs Learned Phase-Transition Divergence",
                f"GT reference exhibits Spearman rho={_fmt_num(rho_gt, 3)} across braid_ratio, "
                f"whereas learned 3-body consensus ghosts exhibit rho={_fmt_num(rho_learned, 3)}{cal_txt}. "
                "Check embedding-noise shortcuts affecting global geodesic ratios near low-loop regimes.",
            )
        )

    # 4. Cross-domain Trunk L2 asymmetry
    l2_block = _as_map(wd.get("per_domain_trunk_l2"))
    dom_means: dict[str, float] = {}
    for dom, d_info in l2_block.items():
        if dom == "all":
            continue
        mv = _to_float(_as_map(d_info).get("mean"))
        if mv is not None and mv > 0.0:
            dom_means[dom] = mv
    if len(dom_means) >= 2:
        hi_dom = max(dom_means, key=lambda d: dom_means[d])
        lo_dom = min(dom_means, key=lambda d: dom_means[d])
        ratio = dom_means[hi_dom] / dom_means[lo_dom]
        if ratio > 2.0:
            hi_conds = _as_map(_as_map(causal.get(hi_dom)).get("conditions"))
            m_l2, _ = _extract_stat(_as_map(hi_conds.get("matched")).get("trunk_l2"), default=float("nan"))
            l2_extra = (
                f" Generated {hi_dom} matched Trunk L2={_fmt_num(m_l2, 2)} "
                f"({_fmt_num(m_l2 / dom_means[hi_dom], 2)}x of its own corpus mean)."
                if math.isfinite(m_l2)
                else ""
            )
            caveats.append(
                (
                    "Cross-Domain Trunk L2 Asymmetry",
                    f"Corpus trunk L2 norms span {_fmt_num(ratio, 2)}x: {hi_dom} mean={_fmt_num(dom_means[hi_dom], 2)} "
                    f"vs {lo_dom} mean={_fmt_num(dom_means[lo_dom], 2)}.{l2_extra}",
                )
            )

    # 5. Known holdout retention change after 4-world expansion
    fc = _as_map(summary.get("four_world_fault_closure"))
    before_q = _as_map(_as_map(ood3.get("quadrant_counts")).get("known_in_atlas_holdout"))
    n_before = _to_float(before_q.get("known_in_atlas"))
    after_block = _as_map(fc.get("known_3world_holdout_after"))
    n_after = _to_float(after_block.get("n_known_in_atlas"))
    n_tot = _to_float(after_block.get("n_total"))
    if n_before is not None and n_after is not None and n_after < n_before:
        exceeded = [
            f"{it.get('label', '?')} ({_fmt_num(it.get('atlas_ood_ratio'), 3)})"
            for it in _as_list(after_block.get("items"))
            if _as_map(it).get("quadrant") != "known_in_atlas"
        ]
        exc_txt = f": {', '.join(html.escape(e) for e in exceeded)}" if exceeded else ""
        tot_txt = f"/{int(n_tot)}" if n_tot is not None else ""
        caveats.append(
            (
                "4-World Atlas Known-Holdout Retention Shift",
                f"Known 3-world holdout retention changed from {int(n_before)}{tot_txt} to "
                f"{int(n_after)}{tot_txt} after adding the 4th cluster{exc_txt} "
                "(global standardization shift across expanded Atlas).",
            )
        )

    # 6. Modular / Maze anchor overlap telemetry
    mc = _as_map(summary.get("maze_corpus"))
    ov = _to_float(mc.get("holdout_vs_corpus_world_overlap_ratio"))
    if ov is not None:
        caveats.append(
            (
                "Maze Holdout Overlap Audit",
                f"Recorded unseen-holdout vs corpus world overlap ratio = {_fmt_num(ov * 100.0, 2)}%.",
            )
        )

    return caveats


# ---------------------------------------------------------------------------
# Figure 1: Maze Geometry Phase Transition & 3-Body Consensus Validation
# ---------------------------------------------------------------------------


def plot_maze_geometry_and_consensus(
    summary: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str = "World #4 Maze Geometry Phase Transition & 3-Body Consensus Ghost Validation",
) -> Path:
    """Plot Maze topological geometry vs braid_ratio (left) and consensus vs controls (right)."""
    out = _ensure_parent(out_path)
    mc = _as_map(summary.get("maze_corpus"))
    corpus = [_as_map(x) for x in _as_list(mc.get("corpus_bodies"))]
    holdouts = [_as_map(x) for x in _as_list(mc.get("unseen_holdout_bodies"))]

    fig = plt.figure(figsize=(19.2, 7.8), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], hspace=0.48, wspace=0.28)
    ax_geo1 = fig.add_subplot(gs[0, 0])
    ax_geo2 = fig.add_subplot(gs[1, 0])
    ax_cons = fig.add_subplot(gs[:, 1])

    if not corpus and not holdouts:
        _draw_placeholder(ax_geo1, "Maze Geometry (Betti-1 & Detour)", "Maze corpus data unavailable")
        _draw_placeholder(ax_geo2, "Maze Geometry (Dead-End & Overlap)", "Maze corpus data unavailable")
        _draw_placeholder(ax_cons, "3-Body Consensus vs Raw & Null", "Maze corpus data unavailable")
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    def _collect_geo(items: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
        res: dict[str, list[float]] = {
            "braid": [],
            "betti_1": [],
            "detour": [],
            "dead_end": [],
            "overlap": [],
        }
        for it in items:
            b = _to_float(it.get("braid_ratio"))
            g = _as_map(it.get("maze_geometry"))
            if b is None or not g:
                continue
            res["braid"].append(b)
            res["betti_1"].append(_to_float(g.get("betti_1"), 0.0) or 0.0)
            res["detour"].append(_to_float(g.get("mean_detour_ratio"), 0.0) or 0.0)
            res["dead_end"].append(_to_float(g.get("dead_end_ratio"), 0.0) or 0.0)
            res["overlap"].append(_to_float(g.get("gt_vs_euclidean_overlap"), 0.0) or 0.0)
        return res

    cg = _collect_geo(corpus)
    hg = _collect_geo(holdouts)

    if cg["braid"] or hg["braid"]:
        # Top-left: Betti-1 & Mean Detour Ratio
        uniq_b = sorted(set(cg["braid"]))
        if uniq_b:
            b1_mean = [
                float(np.mean([v for bv, v in zip(cg["braid"], cg["betti_1"]) if bv == ub]))
                for ub in uniq_b
            ]
            dt_mean = [
                float(np.mean([v for bv, v in zip(cg["braid"], cg["detour"]) if bv == ub]))
                for ub in uniq_b
            ]
            ax_geo1.plot(uniq_b, b1_mean, color=_OI_BLUE, linewidth=2.0, marker="o", label="Betti-1 (corpus mean)")
            ax_geo1.scatter(cg["braid"], cg["betti_1"], color=_OI_SKY, s=26, alpha=0.75, zorder=4)
        if hg["braid"]:
            ax_geo1.scatter(
                hg["braid"], hg["betti_1"], color=_OI_BLUE, marker="*", s=165,
                edgecolor="#0f172a", linewidth=0.8, zorder=6, label="Betti-1 (unseen HO)",
            )
        ax_geo1.set_ylabel("Betti-1 (Loop Count)", fontsize=9.2, fontweight="bold", color=_OI_BLUE)
        ax_geo1.tick_params(axis="y", labelcolor=_OI_BLUE)
        ax_geo1.grid(True, linestyle="--", alpha=0.35)
        ax_geo1.spines["top"].set_visible(False)

        ax_dt = ax_geo1.twinx()
        if uniq_b:
            ax_dt.plot(
                uniq_b, dt_mean, color=_OI_VERMILION, linewidth=2.0, linestyle="--",
                marker="s", label="Mean Detour Ratio",
            )
            ax_dt.scatter(cg["braid"], cg["detour"], color=_OI_ORANGE, s=22, alpha=0.75, zorder=4)
        if hg["braid"]:
            ax_dt.scatter(
                hg["braid"], hg["detour"], color=_OI_VERMILION, marker="D", s=60,
                edgecolor="#0f172a", linewidth=0.8, zorder=6, label="Detour (unseen HO)",
            )
        ax_dt.set_ylabel("Mean Detour Ratio", fontsize=9.2, fontweight="bold", color=_OI_VERMILION)
        ax_dt.tick_params(axis="y", labelcolor=_OI_VERMILION)
        ax_dt.spines["top"].set_visible(False)
        ax_geo1.set_xlabel("braid_ratio", fontsize=9.0, fontweight="bold")
        h1, l1 = ax_geo1.get_legend_handles_labels()
        h2, l2 = ax_dt.get_legend_handles_labels()
        ax_geo1.legend(
            h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.03),
            ncol=2, fontsize=7.6, frameon=True, facecolor="white",
        )

        # Bottom-left: Dead-End Ratio & GT-vs-Euclidean Overlap
        if uniq_b:
            de_mean = [
                float(np.mean([v for bv, v in zip(cg["braid"], cg["dead_end"]) if bv == ub]))
                for ub in uniq_b
            ]
            ov_mean = [
                float(np.mean([v for bv, v in zip(cg["braid"], cg["overlap"]) if bv == ub]))
                for ub in uniq_b
            ]
            ax_geo2.plot(
                uniq_b, de_mean, color=_OI_GREEN, linewidth=2.0, marker="o", label="dead_end_ratio (mean)"
            )
            ax_geo2.plot(
                uniq_b, ov_mean, color=_OI_PURPLE, linewidth=2.0, linestyle="--",
                marker="^", label="gt_vs_euclidean_overlap (mean)",
            )
        if hg["braid"]:
            ax_geo2.scatter(
                hg["braid"], hg["dead_end"], color=_OI_GREEN, marker="*", s=165,
                edgecolor="#0f172a", linewidth=0.8, zorder=6, label="dead_end (unseen HO)",
            )
            ax_geo2.scatter(
                hg["braid"], hg["overlap"], color=_OI_PURPLE, marker="D", s=58,
                edgecolor="#0f172a", linewidth=0.8, zorder=6, label="overlap (unseen HO)",
            )
        ax_geo2.set_xlabel("braid_ratio", fontsize=9.0, fontweight="bold")
        ax_geo2.set_ylabel("Ratio", fontsize=9.2, fontweight="bold")
        ax_geo2.set_ylim(-0.02, 1.02)
        ax_geo2.grid(True, linestyle="--", alpha=0.35)
        ax_geo2.spines["top"].set_visible(False)
        ax_geo2.spines["right"].set_visible(False)
        ax_geo2.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.03),
            ncol=2, fontsize=7.6, frameon=True, facecolor="white",
        )
    else:
        _draw_placeholder(ax_geo1, "Maze Geometry (Betti-1 & Detour)", "Geometry entries missing")
        _draw_placeholder(ax_geo2, "Maze Geometry (Dead-End & Overlap)", "Geometry entries missing")

    # Right panel: Consensus gt_maze_cal vs max(Raw 3 views) vs max(Rewired Null)
    sorted_corpus = sorted(
        corpus,
        key=lambda x: (_to_float(x.get("braid_ratio"), 0.0) or 0.0, int(_to_float(x.get("maze_seed"), 0) or 0)),
    )
    sorted_ho = sorted(holdouts, key=lambda x: str(x.get("key", "")))
    all_items = sorted_corpus + sorted_ho

    labels: list[str] = []
    cons_vals: list[float] = []
    raw_max_vals: list[float] = []
    null_max_vals: list[float] = []
    val_r2_all: list[float] = []
    lcc_all: list[float] = []
    n_beat_both = 0

    for idx_i, it in enumerate(all_items):
        is_ho = idx_i >= len(sorted_corpus)
        br = _to_float(it.get("braid_ratio"), 0.0) or 0.0
        raw_key = str(it.get("key", f"m{idx_i}"))
        if is_ho:
            lbl = raw_key.replace("holdout_", "HO:") + f"\n(b={_fmt_num(br, 2)})"
        else:
            sd = it.get("maze_seed")
            lbl = f"b={_fmt_num(br, 2)}\ns={sd}" if sd is not None else raw_key
        labels.append(lbl)

        cg_d = _as_map(it.get("consensus_ghost"))
        c_val = _to_float(cg_d.get("gt_maze_cal"), 0.0) or 0.0
        lcc_v = _to_float(cg_d.get("largest_component_ratio"))
        if lcc_v is not None:
            lcc_all.append(lcc_v)

        raw_d = _as_map(it.get("raw_3view_gt_cal"))
        r_nums = [_to_float(v) for v in raw_d.values()]
        r_max = max((v for v in r_nums if v is not None), default=0.0)

        null_d = _as_map(it.get("rewired_null_gt_cal"))
        n_nums = [_to_float(v) for v in null_d.values()]
        n_max = max((v for v in n_nums if v is not None), default=0.0)

        cons_vals.append(c_val)
        raw_max_vals.append(r_max)
        null_max_vals.append(n_max)
        if c_val > r_max and c_val > n_max:
            n_beat_both += 1

        vr_d = _as_map(it.get("val_r2"))
        for v in vr_d.values():
            fv = _to_float(v)
            if fv is not None:
                val_r2_all.append(fv)

    x = np.arange(len(all_items), dtype=np.float64)
    if sorted_corpus and sorted_ho:
        # Insert visual gap before unseen holdouts
        x[len(sorted_corpus) :] += 0.45
        sep_x = len(sorted_corpus) - 0.5 + 0.225
        ax_cons.axvline(sep_x, color="#475569", linestyle=":", linewidth=1.5)
        ax_cons.text(
            sep_x + 0.12,
            0.97,
            "Unseen\nHoldout",
            transform=ax_cons.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#334155",
        )

    bw = 0.26
    b_c = ax_cons.bar(
        x - bw, cons_vals, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.65,
        label="3-Body Consensus (gt_maze_cal)",
    )
    ax_cons.bar(
        x, raw_max_vals, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.65,
        label="max(Raw 3 Views)",
    )
    ax_cons.bar(
        x + bw, null_max_vals, width=bw, color=_OI_PURPLE, edgecolor="#0f172a", linewidth=0.65,
        label="max(Rewired Null)",
    )

    for bar in b_c:
        h = bar.get_height()
        ax_cons.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 0.0) + 0.012,
            _fmt_num(h, 2),
            ha="center",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
            color="#0c4a6e",
            rotation=90,
        )

    y_hi = max(max(cons_vals, default=0.5), max(raw_max_vals, default=0.2), max(null_max_vals, default=0.05))
    ax_cons.set_ylim(min(-0.02, min(null_max_vals, default=0.0) - 0.02), max(0.70, y_hi + 0.18))
    ax_cons.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_cons.set_xticks(x)
    ax_cons.set_xticklabels(labels, fontsize=7.6, rotation=32, ha="right")
    ax_cons.set_ylabel("Calibrated Alignment (gt_maze_cal)", fontsize=9.6, fontweight="bold")
    ax_cons.set_title(
        f"Consensus vs max(Raw 3 Views) & max(Rewired Null) [{n_beat_both}/{len(all_items)} beat both]",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_cons.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_cons.spines["top"].set_visible(False)
    ax_cons.spines["right"].set_visible(False)
    ax_cons.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    ov_ratio = _to_float(mc.get("holdout_vs_corpus_world_overlap_ratio"))
    summary_parts = []
    if val_r2_all:
        summary_parts.append(
            f"3-body val_r2: min={_fmt_num(min(val_r2_all), 3)}, mean={_fmt_num(float(np.mean(val_r2_all)), 3)}"
        )
    if lcc_all:
        summary_parts.append(f"LCC: min={_fmt_num(min(lcc_all), 2)}")
    if ov_ratio is not None:
        summary_parts.append(f"HO-corpus overlap={_fmt_num(ov_ratio * 100.0, 1)}%")
    if summary_parts:
        ax_cons.text(
            0.5, -0.22, " | ".join(summary_parts),
            transform=ax_cons.transAxes, ha="center", va="top",
            fontsize=8.2, family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.99)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Two-Axis OOD Fault Map, Phase Transition & LOWO Summary
# ---------------------------------------------------------------------------


def plot_two_axis_ood_and_phase_transition(
    summary: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str = "Two-Axis OOD Fault Map (3-World Atlas), Maze Phase Transition & R-1 LOWO Generality",
) -> Path:
    """Plot 3-panel 2-axis OOD map, phase-transition curve (GT vs learned), and LOWO/axis separation."""
    out = _ensure_parent(out_path)
    ood3 = _as_map(summary.get("three_world_ood"))
    sens_k3 = _as_map(ood3.get("sensitivity_k3"))
    lowo = _as_map(_as_map(summary.get("r1_lowo_validation")).get("primary_k2"))
    lowo_pw = _as_map(lowo.get("per_world"))

    fig = plt.figure(figsize=(22.0, 7.9), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.22, 1.15, 1.02], height_ratios=[1.05, 0.95], hspace=0.42, wspace=0.30)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_pt = fig.add_subplot(gs[:, 1])
    ax_lowo = fig.add_subplot(gs[0, 2])
    ax_axis = fig.add_subplot(gs[1, 2])

    # ---- Panel (A): Two-Axis OOD Fault Map ----
    known_pts = [_as_map(x) for x in _as_list(ood3.get("known_holdout_summary"))]
    maze_c_map = _as_map(ood3.get("maze_corpus_summary"))
    maze_c_pts = [_as_map(v) for v in maze_c_map.values()]
    maze_ho_map = _as_map(ood3.get("maze_unseen_holdout_summary"))
    maze_gt_map = _as_map(ood3.get("maze_gt_summary"))
    maze_gt_pts = [_as_map(v) for v in maze_gt_map.values()]
    bn_pts = [_as_map(x) for x in _as_list(ood3.get("broken_noise_per_item"))]

    has_map = bool(known_pts or maze_c_pts or maze_ho_map or maze_gt_pts or bn_pts)
    if not has_map:
        _draw_placeholder(ax_map, "(A) Two-Axis OOD Fault Map", "3-world OOD evaluation unavailable")
    else:
        cfg_ood = _as_map(ood3.get("config"))
        z_thr = _to_float(cfg_ood.get("struct_threshold_z"), 3.0) or 3.0

        def _xy(items: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
            xs, ys = [], []
            for it in items:
                xv = _to_float(it.get("atlas_ood_ratio"))
                yv = _to_float(it.get("struct_z_score"))
                if xv is not None and yv is not None:
                    xs.append(xv)
                    ys.append(yv)
            return xs, ys

        all_x: list[float] = []
        all_y: list[float] = []
        for grp in (known_pts, maze_c_pts, [_as_map(v) for v in maze_ho_map.values()], maze_gt_pts, bn_pts):
            gx, gy = _xy(grp)
            all_x.extend(gx)
            all_y.extend(gy)

        xmax = max(2.2, max(all_x, default=2.0) * 1.12)
        ymax = max(1500.0, max(all_y, default=1000.0) * 1.8)
        ymin = min(-0.5, min(all_y, default=0.0) - 0.5)

        ax_map.set_yscale("symlog", linthresh=max(z_thr, 1.0))
        ax_map.axvspan(0.0, 1.0, ymin=0.0, ymax=1.0, color="#f0fdf4", alpha=0.35, zorder=0)
        ax_map.axvspan(1.0, xmax, ymin=0.0, ymax=1.0, color="#fff7ed", alpha=0.35, zorder=0)
        ax_map.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.6, zorder=2)
        ax_map.axhline(z_thr, color="#334155", linestyle="--", linewidth=1.5, zorder=2)

        kx, ky = _xy(known_pts)
        if kx:
            ax_map.scatter(kx, ky, c=_OI_GREEN, marker="o", s=72, edgecolor="#0f172a", linewidth=0.7, label=f"Known Holdout ({len(kx)})", zorder=5)
        mx, my = _xy(maze_c_pts)
        if mx:
            ax_map.scatter(mx, my, c=_OI_BLUE, marker="s", s=64, edgecolor="#0f172a", linewidth=0.65, label=f"Maze Corpus ({len(mx)})", zorder=5)
        hx, hy = _xy([_as_map(v) for v in maze_ho_map.values()])
        if hx:
            ax_map.scatter(hx, hy, c=_OI_VERMILION, marker="*", s=210, edgecolor="#0f172a", linewidth=0.8, label=f"Maze Unseen HO ({len(hx)})", zorder=7)
        gx_r, gy_r = _xy(maze_gt_pts)
        if gx_r:
            ax_map.scatter(gx_r, gy_r, c=_OI_ORANGE, marker="D", s=68, edgecolor="#0f172a", linewidth=0.75, label=f"Maze GT Ref ({len(gx_r)})", zorder=6)
        bx, by = _xy(bn_pts)
        if bx:
            ax_map.scatter(bx, by, c=_OI_SLATE, marker="x", s=58, linewidth=1.7, label=f"Broken Noise ({len(bx)})", zorder=4)

        ax_map.set_xlim(0.0, xmax)
        ax_map.set_ylim(ymin, ymax)
        # Quadrant labels placed at outer corners inside plot
        ax_map.text(0.03, 0.96, "Q-I: Known\nin Atlas", transform=ax_map.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold", color="#065f46")
        ax_map.text(0.97, 0.96, "Q-II: Unknown\nFrontier", transform=ax_map.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color="#9a3412")
        ax_map.text(0.03, 0.04, "Q-IV:\nDegenerate", transform=ax_map.transAxes, ha="left", va="bottom", fontsize=7.4, fontweight="bold", color="#475569")
        ax_map.text(0.97, 0.04, "Q-III: Broken\nNoise", transform=ax_map.transAxes, ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")

        ax_map.set_xlabel("Axis 1: Atlas OOD Ratio (Threshold = 1.0)", fontsize=9.4, fontweight="bold")
        ax_map.set_ylabel(f"Axis 2: Intrinsic Struct Z-Score (symlog, Thr = {_fmt_num(z_thr, 1)})", fontsize=9.2, fontweight="bold")
        ax_map.set_title("(A) Two-Axis OOD Fault Map (4 Quadrants)", fontsize=10.8, fontweight="bold", pad=10)
        ax_map.grid(True, linestyle="--", alpha=0.30)
        ax_map.spines["top"].set_visible(False)
        ax_map.spines["right"].set_visible(False)
        ax_map.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.14),
            ncol=2, fontsize=7.7, frameon=True, facecolor="white",
        )

    # ---- Panel (B): Phase Transition Curve (GT vs Learned k=2 & k=3) ----
    pt_k2 = _as_map(ood3.get("phase_transition_curve"))
    rows_k2 = [_as_map(r) for r in _as_list(pt_k2.get("by_braid_ratio"))]
    pt_k3 = _as_map(sens_k3.get("phase_transition_curve"))
    rows_k3 = [_as_map(r) for r in _as_list(pt_k3.get("by_braid_ratio"))]

    gt_pairs = sorted(
        (bv, rv)
        for k, v in maze_gt_map.items()
        for bv, rv in [(_parse_regime_braid(k), _to_float(_as_map(v).get("atlas_ood_ratio")))]
        if bv is not None and rv is not None
    )

    if not rows_k2 and not gt_pairs:
        _draw_placeholder(ax_pt, "(B) Phase Transition Curve", "Phase transition data unavailable")
    else:
        rho_gt = _spearman_rho([p[0] for p in gt_pairs], [p[1] for p in gt_pairs]) if gt_pairs else None
        rho_k2_all = _to_float(pt_k2.get("spearman_rho_all_corpus"))
        rho_k3_all = _to_float(pt_k3.get("spearman_rho_all_corpus"))

        if gt_pairs:
            ax_pt.plot(
                [p[0] for p in gt_pairs], [p[1] for p in gt_pairs],
                color=_OI_VERMILION, linewidth=2.3, marker="D", markersize=6.8,
                markeredgecolor="#0f172a", markeredgewidth=0.6,
                label=f"GT Reference (rho={_fmt_num(rho_gt, 3)})", zorder=6,
            )

        if rows_k2:
            rows_k2_s = sorted(rows_k2, key=lambda r: _to_float(r.get("braid_ratio"), 0.0) or 0.0)
            bx = [_to_float(r.get("braid_ratio"), 0.0) or 0.0 for r in rows_k2_s]
            bm = [_to_float(r.get("mean_atlas_ood_ratio"), 0.0) or 0.0 for r in rows_k2_s]
            bs = [_to_float(r.get("std_atlas_ood_ratio"), 0.0) or 0.0 for r in rows_k2_s]
            ax_pt.errorbar(
                bx, bm, yerr=bs, color=_OI_BLUE, linewidth=2.2, marker="o", markersize=6.5,
                capsize=4, label=f"Consensus k=2 mean±std (rho={_fmt_num(rho_k2_all, 3)})", zorder=5,
            )
            sx, sy = [], []
            for r in rows_k2_s:
                br = _to_float(r.get("braid_ratio"))
                for ps in _as_list(r.get("per_seed")):
                    sv = _to_float(_as_map(ps).get("atlas_ood_ratio"))
                    if br is not None and sv is not None:
                        sx.append(br)
                        sy.append(sv)
            if sx:
                ax_pt.scatter(sx, sy, color=_OI_SKY, s=30, alpha=0.80, edgecolor="#0369a1", linewidth=0.5, label="Consensus k=2 seeds", zorder=4)

        if rows_k3:
            rows_k3_s = sorted(rows_k3, key=lambda r: _to_float(r.get("braid_ratio"), 0.0) or 0.0)
            bx3 = [_to_float(r.get("braid_ratio"), 0.0) or 0.0 for r in rows_k3_s]
            bm3 = [_to_float(r.get("mean_atlas_ood_ratio"), 0.0) or 0.0 for r in rows_k3_s]
            ax_pt.plot(
                bx3, bm3, color=_OI_PURPLE, linewidth=1.8, linestyle=":", marker="^", markersize=5.8,
                label=f"Consensus k=3 sens. (rho={_fmt_num(rho_k3_all, 3)})", zorder=4,
            )

        # Unseen holdout points
        ho_offsets = [(-0.015, -0.14), (0.045, -0.135)]
        for idx_h, (hk, hv) in enumerate(sorted(maze_ho_map.items())):
            hm = _as_map(hv)
            hb = _to_float(hm.get("braid_ratio"))
            hr = _to_float(hm.get("atlas_ood_ratio"))
            if hb is not None and hr is not None:
                ax_pt.scatter(
                    [hb], [hr], color=_OI_GREEN, marker="*", s=220,
                    edgecolor="#0f172a", linewidth=0.8, zorder=8,
                    label="Unseen Holdout" if idx_h == 0 else None,
                )
                dx_o, dy_o = ho_offsets[idx_h % len(ho_offsets)]
                if "tree" in hk:
                    dx_o, dy_o = (0.06, -0.13)
                elif "mid_loop" in hk:
                    dx_o, dy_o = (0.03, -0.135)
                short_h = hk.replace("holdout_", "HO:")
                ax_pt.annotate(
                    f"{short_h}\n({_fmt_num(hr, 3)})",
                    xy=(hb, hr),
                    xytext=(hb + dx_o, hr + dy_o),
                    fontsize=7.2,
                    fontweight="bold",
                    color="#065f46",
                    ha="center",
                    arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 0.9},
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f0fdf4", "edgecolor": "#009E73", "alpha": 0.95},
                )

        ax_pt.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.6, label="OOD Threshold = 1.0")
        ax_pt.set_xlabel("braid_ratio (0.00 = Tree, 0.80 = Dense Loops)", fontsize=9.4, fontweight="bold")
        ax_pt.set_ylabel("Axis 1: Atlas OOD Ratio", fontsize=9.4, fontweight="bold")
        ax_pt.set_title("(B) Phase Transition: GT Reference vs Learned Consensus", fontsize=10.8, fontweight="bold", pad=10)
        ax_pt.set_xlim(-0.04, 0.86)
        ax_pt.grid(True, linestyle="--", alpha=0.35)
        ax_pt.spines["top"].set_visible(False)
        ax_pt.spines["right"].set_visible(False)
        ax_pt.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.14),
            ncol=2, fontsize=7.6, frameon=True, facecolor="white",
        )

    # ---- Panel (C-top): R-1 LOWO Generality Ranges ----
    if not lowo_pw:
        _draw_placeholder(ax_lowo, "(C1) R-1 LOWO Generality", "LOWO validation unavailable")
    else:
        w_keys = [w for w in ("pendulum", "lorenz", "modular") if w in lowo_pw] + [
            w for w in sorted(lowo_pw.keys()) if w not in ("pendulum", "lorenz", "modular")
        ]
        y_pos = np.arange(len(w_keys), dtype=np.float64)
        ax_lowo.set_xscale("symlog", linthresh=1.5)
        max_x_hi = 2.0
        for i, wk in enumerate(w_keys):
            wd_i = _as_map(lowo_pw[wk])
            k_vals = [v for v in (_to_float(_as_map(x).get("atlas_ood_ratio")) for x in _as_list(wd_i.get("known_items"))) if v is not None]
            u_vals = [v for v in (_to_float(_as_map(x).get("atlas_ood_ratio")) for x in _as_list(wd_i.get("unknown_items"))) if v is not None]
            auroc = _to_float(wd_i.get("auroc_ood_ratio"))
            if k_vals:
                ax_lowo.plot([min(k_vals), max(k_vals)], [i + 0.14, i + 0.14], color=_OI_GREEN, linewidth=4.5, solid_capstyle="round", label="Known OOD ratio" if i == 0 else None)
                ax_lowo.scatter(k_vals, [i + 0.14] * len(k_vals), color=_OI_GREEN, s=26, zorder=5)
            if u_vals:
                ax_lowo.plot([min(u_vals), max(u_vals)], [i - 0.14, i - 0.14], color=_OI_VERMILION, linewidth=4.5, solid_capstyle="round", label="Unknown OOD ratio" if i == 0 else None)
                ax_lowo.scatter(u_vals, [i - 0.14] * len(u_vals), color=_OI_VERMILION, s=26, zorder=5)
                max_x_hi = max(max_x_hi, max(u_vals))
            ax_lowo.text(
                1.02, i, f"AUC={_fmt_num(auroc, 3)}",
                transform=ax_lowo.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.8, fontweight="bold", color="#0f172a",
            )
        ax_lowo.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.4)
        ax_lowo.set_yticks(y_pos)
        ax_lowo.set_yticklabels([_WORLD_DISPLAY.get(w, w.title()) for w in w_keys], fontsize=8.6, fontweight="bold")
        ax_lowo.set_xlim(0.2, max_x_hi * 1.35)
        ax_lowo.set_xlabel("OOD Ratio (symlog)", fontsize=8.6, fontweight="bold")
        ax_lowo.set_title("(C1) R-1 LOWO (k=2): Known vs Unknown", fontsize=10.2, fontweight="bold", pad=26)
        ax_lowo.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax_lowo.spines["top"].set_visible(False)
        ax_lowo.spines["right"].set_visible(False)
        ax_lowo.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=7.2, frameon=True, facecolor="white")

    # ---- Panel (C-bottom): Axis 1 vs Axis 2 Separation ----
    auroc_d = _as_map(ood3.get("auroc"))
    bn_diag = _as_map(ood3.get("broken_noise_diagnostics"))
    bn_n = _to_float(bn_diag.get("n_broken_noise"))
    bn_tot = _to_float(bn_diag.get("n_total"))
    bn_rej = (bn_n / bn_tot) if (bn_n is not None and bn_tot is not None and bn_tot > 0) else None

    sep_specs = [
        ("Axis 1 AUROC\n(Maze vs Known)", _to_float(auroc_d.get("axis1_ood_ratio_maze_vs_known_holdout")), _OI_ORANGE),
        ("Axis 2 AUROC\n(All vs Null)", _to_float(auroc_d.get("axis2_all_structured_vs_rewired_null")), _OI_BLUE),
        ("Axis 2 AUROC\n(Maze vs Null)", _to_float(auroc_d.get("axis2_maze_vs_rewired_null")), _OI_SKY),
        ("Broken Noise\nRejection (3W)", bn_rej, _OI_GREEN),
    ]
    valid_specs = [(lbl, val, col) for lbl, val, col in sep_specs if val is not None]
    if not valid_specs:
        _draw_placeholder(ax_axis, "(C2) Axis 1 / Axis 2 Separation", "AUROC metrics unavailable")
    else:
        ay = np.arange(len(valid_specs), dtype=np.float64)
        vals = [v for _, v, _ in valid_specs]
        cols = [c for _, _, c in valid_specs]
        bars = ax_axis.barh(ay, vals, height=0.58, color=cols, edgecolor="#0f172a", linewidth=0.7)
        for bar, val in zip(bars, vals):
            ax_axis.text(
                min(val + 0.02, 1.03), bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(val, 4), ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0f172a",
            )
        ax_axis.set_yticks(ay)
        ax_axis.set_yticklabels([lbl for lbl, _, _ in valid_specs], fontsize=8.0, fontweight="bold")
        ax_axis.set_xlim(0.0, 1.18)
        ax_axis.invert_yaxis()
        ax_axis.set_xlabel("Score / Rate", fontsize=8.6, fontweight="bold")
        ax_axis.set_title("(C2) Axis 1 vs Axis 2 Separation Summary", fontsize=10.2, fontweight="bold", pad=8)
        ax_axis.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax_axis.spines["top"].set_visible(False)
        ax_axis.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.99)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: 4-World Fault Closure Trajectory & Threshold Shifts
# ---------------------------------------------------------------------------


def plot_four_world_fault_closure(
    summary: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str = "4-World Atlas Fault Closure: Before (3W) vs After (4W) Trajectories & Robustness",
) -> Path:
    """Plot Before/After OOD trajectories, per-cluster threshold shifts, and noise rejection."""
    out = _ensure_parent(out_path)
    ood3 = _as_map(summary.get("three_world_ood"))
    fc = _as_map(summary.get("four_world_fault_closure"))
    transitions = _as_map(fc.get("unseen_maze_transitions"))

    fig = plt.figure(figsize=(19.2, 7.2), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 1.05, 0.85], wspace=0.30)
    ax_slope = fig.add_subplot(gs[0, 0])
    ax_thr = fig.add_subplot(gs[0, 1])
    ax_rej = fig.add_subplot(gs[0, 2])

    # ---- Panel (A): Before (3W) -> After (4W) Slope Chart ----
    known_before = [_as_map(x) for x in _as_list(ood3.get("known_holdout_summary"))]
    known_after_block = _as_map(fc.get("known_3world_holdout_after"))
    known_after = [_as_map(x) for x in _as_list(known_after_block.get("items"))]

    if not transitions and not known_after:
        _draw_placeholder(ax_slope, "(A) 3W -> 4W Fault Closure Trajectory", "Fault closure data unavailable")
    else:
        max_y = 1.25
        # Known 3W holdout pairs
        n_pairs = min(len(known_before), len(known_after))
        for i in range(n_pairs):
            rb = _to_float(known_before[i].get("atlas_ood_ratio"))
            ra = _to_float(known_after[i].get("atlas_ood_ratio"))
            if rb is None or ra is None:
                continue
            max_y = max(max_y, rb, ra)
            crossed = ra > 1.0 and rb <= 1.0
            col = _OI_PURPLE if crossed else _OI_GREEN
            lw = 2.4 if crossed else 1.4
            alpha = 0.95 if crossed else 0.65
            lbl = None
            if crossed:
                lbl = f"Known HO shift >1.0 ({known_after[i].get('label', '?')}: {_fmt_num(ra, 3)})"
            elif i == 0:
                lbl = "Known 3W HO (retained)"
            ax_slope.plot([0, 1], [rb, ra], color=col, linewidth=lw, alpha=alpha, marker="o", markersize=6.0, label=lbl, zorder=4 if crossed else 3)
            if crossed:
                ax_slope.annotate(
                    f"{known_after[i].get('label', '?')}\n{_fmt_num(rb, 3)}→{_fmt_num(ra, 3)}",
                    xy=(1.0, ra), xytext=(1.06, ra + 0.06),
                    fontsize=7.2, fontweight="bold", color=_OI_PURPLE,
                    arrowprops={"arrowstyle": "->", "color": _OI_PURPLE, "lw": 0.9},
                )

        # Unseen mazes
        mz_colors = {"holdout_tree": _OI_VERMILION, "holdout_mid_loop": _OI_BLUE}
        mz_offsets = {"holdout_tree": (1.06, 0.80), "holdout_mid_loop": (1.06, 0.48)}
        for mkey, mval in sorted(transitions.items()):
            md = _as_map(mval)
            bf = _as_map(md.get("before_3world"))
            af = _as_map(md.get("after_4world"))
            rb = _to_float(bf.get("atlas_ood_ratio"))
            ra = _to_float(af.get("atlas_ood_ratio"))
            if rb is None or ra is None:
                continue
            max_y = max(max_y, rb, ra)
            col = mz_colors.get(mkey, _OI_ORANGE)
            short_m = mkey.replace("holdout_", "HO:")
            cb = str(bf.get("closest_cluster", "?"))
            ca = str(af.get("closest_cluster", "?"))
            ax_slope.plot([0, 1], [rb, ra], color=col, linewidth=2.8, marker="*", markersize=11.5, label=f"{short_m} ({cb}→{ca})", zorder=6)
            tx, ty = mz_offsets.get(mkey, (1.06, ra))
            ax_slope.annotate(
                f"{short_m}\n{_fmt_num(rb, 3)}→{_fmt_num(ra, 3)}\n({cb}→{ca})",
                xy=(1.0, ra), xytext=(tx, ty),
                fontsize=7.2, fontweight="bold", color=col, va="center",
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": col, "alpha": 0.92},
            )

        ax_slope.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.6, label="OOD Threshold = 1.0")
        ax_slope.set_xticks([0, 1])
        ax_slope.set_xticklabels([
            f"Before: 3W Atlas\n(n={_fmt(ood3.get('atlas_size'), 0)})",
            f"After: 4W Atlas\n(n={_fmt(fc.get('atlas_size'), 0)})",
        ], fontsize=9.0, fontweight="bold")
        ax_slope.set_xlim(-0.14, 1.56)
        ax_slope.set_ylim(0.0, max_y + 0.16)
        ax_slope.set_ylabel("Axis 1: Atlas OOD Ratio", fontsize=9.4, fontweight="bold")
        ax_slope.set_title("(A) 3-World → 4-World Fault Closure Trajectory", fontsize=10.8, fontweight="bold", pad=10)
        ax_slope.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_slope.spines["top"].set_visible(False)
        ax_slope.spines["right"].set_visible(False)
        ax_slope.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5, frameon=True, facecolor="white")

    # ---- Panel (B): Per-Cluster Threshold Shifts (Local & Geodesic) ----
    loc3 = _as_map(ood3.get("per_cluster_thresholds"))
    loc4 = _as_map(fc.get("per_cluster_thresholds"))
    geo3 = _as_map(ood3.get("geo_per_cluster_thresholds"))
    geo4 = _as_map(fc.get("geo_per_cluster_thresholds"))
    clusters = [c for c in _WORLD_ORDER if c in (set(loc3) | set(loc4) | set(geo3) | set(geo4))]
    if not clusters:
        _draw_placeholder(ax_thr, "(B) Per-Cluster Thresholds", "Threshold data unavailable")
    else:
        cx = np.arange(len(clusters), dtype=np.float64)
        bw = 0.20
        l3v = [_to_float(loc3.get(c), 0.0) or 0.0 for c in clusters]
        l4v = [_to_float(loc4.get(c), 0.0) or 0.0 for c in clusters]
        g3v = [_to_float(geo3.get(c), 0.0) or 0.0 for c in clusters]
        g4v = [_to_float(geo4.get(c), 0.0) or 0.0 for c in clusters]
        ax_thr.bar(cx - 1.5 * bw, l3v, width=bw, color=_OI_SKY, edgecolor="#0f172a", linewidth=0.6, label="Local (3W)")
        ax_thr.bar(cx - 0.5 * bw, l4v, width=bw, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.6, label="Local (4W)")
        ax_thr.bar(cx + 0.5 * bw, g3v, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.6, hatch="//", label="Geodesic (3W)")
        ax_thr.bar(cx + 1.5 * bw, g4v, width=bw, color=_OI_VERMILION, edgecolor="#0f172a", linewidth=0.6, hatch="//", label="Geodesic (4W)")
        ymax_t = max(max(l3v + l4v + g3v + g4v, default=1.0), 0.5)
        ax_thr.set_ylim(0.0, ymax_t * 1.24)
        ax_thr.set_xticks(cx)
        ax_thr.set_xticklabels([c.title() for c in clusters], fontsize=9.0, fontweight="bold")
        ax_thr.set_ylabel("Cluster Distance Threshold", fontsize=9.4, fontweight="bold")
        ax_thr.set_title("(B) Cluster Threshold Shifts (3W vs 4W)", fontsize=10.8, fontweight="bold", pad=10)
        ax_thr.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_thr.spines["top"].set_visible(False)
        ax_thr.spines["right"].set_visible(False)
        ax_thr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    # ---- Panel (C): Broken Noise Rejection & Known Holdout Retention ----
    bn3 = _as_map(ood3.get("broken_noise_diagnostics"))
    bn4 = _as_map(fc.get("broken_noise_22_after"))
    kh3_q = _as_map(_as_map(ood3.get("quadrant_counts")).get("known_in_atlas_holdout"))
    kh4 = _as_map(fc.get("known_3world_holdout_after"))

    def _rate(num: Any, den: Any) -> tuple[float | None, str]:
        nv, dv = _to_float(num), _to_float(den)
        if nv is None or dv is None or dv <= 0:
            return None, "N/A"
        return nv / dv, f"{int(nv)}/{int(dv)}"

    r_items = [
        ("Broken Noise\nRej. (3W)", *_rate(bn3.get("n_broken_noise"), bn3.get("n_total")), _OI_GREEN),
        ("Broken Noise\nRej. (4W)", *_rate(bn4.get("n_broken_noise"), bn4.get("n_total")), _OI_BLUE),
        ("Known HO\nRet. (3W)", *_rate(kh3_q.get("known_in_atlas"), sum(_to_float(v, 0.0) or 0.0 for v in kh3_q.values()) if kh3_q else None), _OI_ORANGE),
        ("Known HO\nRet. (4W)", *_rate(kh4.get("n_known_in_atlas"), kh4.get("n_total")), _OI_PURPLE),
    ]
    r_valid = [(lbl, rv, txt, col) for lbl, rv, txt, col in r_items if rv is not None]
    if not r_valid:
        _draw_placeholder(ax_rej, "(C) Rejection & Retention", "Count summaries unavailable")
    else:
        rx = np.arange(len(r_valid), dtype=np.float64)
        bars = ax_rej.bar(rx, [x[1] for x in r_valid], width=0.58, color=[x[3] for x in r_valid], edgecolor="#0f172a", linewidth=0.7)
        for bar, (_, rv, txt, _) in zip(bars, r_valid):
            ax_rej.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + 0.025,
                f"{_fmt_num(rv * 100.0, 1)}%\n({txt})",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a",
            )
        ax_rej.set_xticks(rx)
        ax_rej.set_xticklabels([x[0] for x in r_valid], fontsize=7.8, fontweight="bold")
        ax_rej.set_ylim(0.0, 1.24)
        ax_rej.set_ylabel("Fraction", fontsize=9.4, fontweight="bold")
        ax_rej.set_title("(C) Broken Noise & Known HO (3W vs 4W)", fontsize=10.6, fontweight="bold", pad=10)
        ax_rej.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_rej.spines["top"].set_visible(False)
        ax_rej.spines["right"].set_visible(False)
        z3 = _to_float(bn3.get("max_struct_z_score"))
        z4 = _to_float(bn4.get("max_struct_z_score"))
        if z3 is not None or z4 is not None:
            ax_rej.text(
                0.5, -0.18,
                f"max noise struct_z: 3W={_fmt_num(z3, 2)} | 4W={_fmt_num(z4, 2)} (thr=3.0)",
                transform=ax_rej.transAxes, ha="center", va="top", fontsize=7.6, family="monospace",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.99)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: 4-World Weight Diffusion Causal Comparison, L2/SVD & OFAT
# ---------------------------------------------------------------------------


def plot_four_world_wd_causal_and_ofat(
    summary: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str = "4-World Unified Weight Diffusion: 6-Condition Causal Eval, L2/SVD Diagnostics & OFAT",
) -> Path:
    """Plot 4-world 0-grad causal bars, Trunk L2 & SVD ceiling, and OFAT ON vs OFF ablation."""
    out = _ensure_parent(out_path)
    wd = _as_map(summary.get("four_world_wd"))
    causal = _as_map(wd.get("causal_evaluation"))
    ofat = _as_map(summary.get("ofat_cond_ood_decay"))
    cmp_oo = _as_map(ofat.get("comparison_on_vs_off"))
    l2_block = _as_map(wd.get("per_domain_trunk_l2"))
    svd_ceil = _as_map(wd.get("svd_reconstruction_ceiling"))

    fig = plt.figure(figsize=(23.8, 11.4), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.05, 1.0], hspace=0.46, wspace=0.44)

    # ---- Top Row: 4-World x 6-Condition Causal Bars ----
    for idx_w, wname in enumerate(_WORLD_ORDER):
        ax = fig.add_subplot(gs[0, idx_w])
        w_entry = _as_map(causal.get(wname))
        conds = _as_map(w_entry.get("conditions"))
        if not conds:
            _draw_placeholder(ax, _WORLD_DISPLAY[wname], "Causal data unavailable")
            continue

        metric_key, metric_lbl = _primary_probe_metric(conds)
        means, stds = [], []
        for ckey, _ in _COND_ORDER:
            cm = _as_map(conds.get(ckey))
            mm, ss = _extract_stat(cm.get(metric_key))
            means.append(mm)
            stds.append(ss)

        x = np.arange(len(_COND_ORDER), dtype=np.float64)
        bar_cols = [_OI_SLATE, _OI_BLUE, _OI_VERMILION, _OI_ORANGE, _OI_PURPLE, _OI_DARK]
        bars = ax.bar(
            x, means, width=0.68, yerr=stds, capsize=3,
            color=bar_cols, edgecolor="#0f172a", linewidth=0.65, alpha=0.92,
        )
        y_low = min(0.0, min(m - s for m, s in zip(means, stds)) - 0.08)
        y_hi = max(1.16, max(m + s for m, s in zip(means, stds)) + 0.16)
        for bar, mv, sv in zip(bars, means, stds):
            y_pos = (max(mv, 0.0) + sv + 0.025) if mv >= 0 else (mv - sv - 0.03)
            va = "bottom" if mv >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                _fmt_num(mv, 3),
                ha="center", va=va, fontsize=7.0, fontweight="bold", color="#0f172a",
            )

        ax.axhline(0.0, color="#64748b", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in _COND_ORDER], fontsize=7.3, fontweight="bold")
        ax.set_ylim(y_low, y_hi)
        ax.set_ylabel(metric_lbl, fontsize=8.8, fontweight="bold")
        ax.set_title(
            f"{_WORLD_DISPLAY[wname]}{_world_wd_gate_badge(summary, wname)}",
            fontsize=10.6, fontweight="bold", pad=8,
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- Bottom-Left (col 0): Per-Domain Trunk L2 Asymmetry ----
    ax_l2 = fig.add_subplot(gs[1, 0])
    doms_l2 = [d for d in _WORLD_ORDER if d in l2_block]
    if not doms_l2:
        _draw_placeholder(ax_l2, "Trunk L2 Norm Asymmetry", "L2 telemetry unavailable")
    else:
        lx = np.arange(len(doms_l2), dtype=np.float64)
        bw = 0.25
        corp_m = [_to_float(_as_map(l2_block[d]).get("mean"), 0.0) or 0.0 for d in doms_l2]
        corp_s = [_to_float(_as_map(l2_block[d]).get("std"), 0.0) or 0.0 for d in doms_l2]
        gen_m = [_extract_stat(_as_map(_as_map(_as_map(causal.get(d)).get("conditions")).get("matched")).get("trunk_l2"))[0] for d in doms_l2]
        gen_r = [_extract_stat(_as_map(_as_map(_as_map(causal.get(d)).get("conditions")).get("rewired_deg")).get("trunk_l2"))[0] for d in doms_l2]

        ax_l2.bar(lx - bw, corp_m, width=bw, yerr=corp_s, capsize=2.5, color=_OI_BLUE, edgecolor="#0f172a", linewidth=0.6, label="Corpus mean±std")
        ax_l2.bar(lx, gen_m, width=bw, color=_OI_GREEN, edgecolor="#0f172a", linewidth=0.6, label="Gen: matched")
        ax_l2.bar(lx + bw, gen_r, width=bw, color=_OI_ORANGE, edgecolor="#0f172a", linewidth=0.6, label="Gen: rewired_deg")
        for i_d in range(len(doms_l2)):
            ax_l2.text(lx[i_d] - bw, corp_m[i_d] + corp_s[i_d] + 0.7, _fmt_num(corp_m[i_d], 1), ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=_OI_BLUE)
            ax_l2.text(lx[i_d], gen_m[i_d] + 0.7, _fmt_num(gen_m[i_d], 1), ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#065f46")
        ymax_l2 = max(max(corp_m + gen_m + gen_r, default=10.0), 10.0)
        ax_l2.set_ylim(0.0, ymax_l2 * 1.24)
        ax_l2.set_xticks(lx)
        ax_l2.set_xticklabels([d.title() for d in doms_l2], fontsize=8.4, fontweight="bold")
        ax_l2.set_ylabel("Trunk L2 Norm", fontsize=9.0, fontweight="bold")
        pos_c = [v for v in corp_m if v > 0]
        asym_txt = f" (max/min={_fmt_num(max(pos_c)/min(pos_c), 2)}x)" if len(pos_c) >= 2 else ""
        ax_l2.set_title(f"Trunk L2 Balance{asym_txt}", fontsize=10.2, fontweight="bold", pad=8)
        ax_l2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_l2.spines["top"].set_visible(False)
        ax_l2.spines["right"].set_visible(False)
        ax_l2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.2, frameon=True, facecolor="white")

    # ---- Bottom-Mid-Left (col 1): SVD Reconstruction Ceiling ----
    ax_svd = fig.add_subplot(gs[1, 1])
    by_ld = _as_map(svd_ceil.get("by_latent_dim"))
    dims = sorted((int(k), _as_map(v)) for k, v in by_ld.items() if str(k).isdigit())
    if not dims:
        _draw_placeholder(ax_svd, "SVD Reconstruction Ceiling", "SVD ceiling data unavailable")
    else:
        dx = [d for d, _ in dims]
        for wname in _WORLD_ORDER:
            ys = [_to_float(_as_map(info.get("per_domain_mean_rel_l2_error")).get(wname)) for _, info in dims]
            if any(v is not None for v in ys):
                ax_svd.plot(
                    dx, [0.0 if v is None else v for v in ys],
                    color=_WORLD_COLORS[wname], linewidth=2.0, marker="o",
                    label=wname.title(),
                )
        evrs = [_to_float(info.get("explained_variance_ratio")) for _, info in dims]
        ax_svd.set_xticks(dx)
        ax_svd.set_xticklabels([f"d={d}\n({_fmt_num((e or 0)*100, 0)}%)" for d, e in zip(dx, evrs)], fontsize=7.6)
        ax_svd.set_ylim(-0.02, 1.05)
        ax_svd.set_ylabel("Mean Relative L2 Error", fontsize=9.0, fontweight="bold")
        cum2d = _to_float(_as_map(svd_ceil.get("svd_variance_ratios")).get("cumulative_2d"))
        vr_txt = f" [2D={_fmt_num(cum2d * 100, 1)}%]" if cum2d is not None else ""
        ax_svd.set_title(f"SVD Reconstruction Ceiling{vr_txt}", fontsize=10.2, fontweight="bold", pad=8)
        ax_svd.grid(True, linestyle="--", alpha=0.35)
        ax_svd.spines["top"].set_visible(False)
        ax_svd.spines["right"].set_visible(False)
        ax_svd.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.4, frameon=True, facecolor="white")

    # ---- Bottom-Mid-Right (col 2): OFAT OOD Gate & Bit-Invariance ----
    ax_gate = fig.add_subplot(gs[1, 2])
    ofat_worlds = [w for w in _WORLD_ORDER if w in cmp_oo]
    if not ofat_worlds:
        _draw_placeholder(ax_gate, "OFAT: OOD Gate & Max |ΔW|", "OFAT comparison unavailable")
    else:
        gx_labels, g_on_vals, wdiff_vals, g_cols = [], [], [], []
        short_cond = {"matched": "M", "swapped": "S", "rewired_deg": "RD", "rewired_er": "RE"}
        for wname in ofat_worlds:
            w_cmp = _as_map(cmp_oo.get(wname))
            w_s = {"pendulum": "Pen", "lorenz": "Lor", "modular": "Mod", "maze": "Mz"}.get(wname, wname[:3].title())
            for ck in _WD_COND_KEYS:
                if ck not in w_cmp:
                    continue
                ent = _as_map(w_cmp.get(ck))
                gx_labels.append(f"{w_s}:{short_cond[ck]}")
                g_on_vals.append(_to_float(ent.get("ood_gate_on"), 1.0) or 0.0)
                wdiff_vals.append(_to_float(ent.get("weight_max_abs_diff"), 0.0) or 0.0)
                g_cols.append(_WD_COND_COLORS[ck])
        ix = np.arange(len(gx_labels), dtype=np.float64)
        ax_gate.bar(ix, g_on_vals, width=0.62, color=g_cols, edgecolor="#0f172a", linewidth=0.55, alpha=0.88, label="ood_gate (ON)")
        ax_wd = ax_gate.twinx()
        ax_wd.plot(ix, wdiff_vals, color=_OI_DARK, linestyle="None", marker="D", markersize=5.2, markerfacecolor="white", markeredgewidth=1.4, label="max|ΔW| (ON-OFF)")
        ax_gate.set_xticks(ix)
        ax_gate.set_xticklabels(gx_labels, fontsize=6.8, rotation=48, ha="right")
        ax_gate.set_ylim(-0.04, 1.22)
        ax_gate.set_ylabel("OOD Gate (ON)", fontsize=8.8, fontweight="bold")
        ax_wd.set_ylim(-0.08, max(1.8, max(wdiff_vals, default=1.0) * 1.18))
        ax_wd.set_ylabel("max |ΔW|", fontsize=8.6, fontweight="bold", labelpad=6)
        ax_gate.set_title("OFAT: OOD Gate & Weight Diff", fontsize=10.2, fontweight="bold", pad=8)
        ax_gate.grid(True, axis="y", linestyle="--", alpha=0.32)
        ax_gate.spines["top"].set_visible(False)
        ax_wd.spines["top"].set_visible(False)
        h1, l1 = ax_gate.get_legend_handles_labels()
        h2, l2 = ax_wd.get_legend_handles_labels()
        ax_gate.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.0, frameon=True, facecolor="white")

    # ---- Bottom-Right (col 3): OFAT Probe Delta (ON - OFF) ----
    ax_dp = fig.add_subplot(gs[1, 3])
    if not ofat_worlds:
        _draw_placeholder(ax_dp, "OFAT: Probe Δ (ON − OFF)", "OFAT comparison unavailable")
    else:
        px = np.arange(len(ofat_worlds), dtype=np.float64)
        bw = 0.20
        all_d: list[float] = []
        for idx_c, ck in enumerate(_WD_COND_KEYS):
            d_vals = [
                _normalize_zero(_to_float(_as_map(_as_map(cmp_oo.get(w)).get(ck)).get("probe_delta_on_minus_off"), 0.0) or 0.0, 4)
                for w in ofat_worlds
            ]
            all_d.extend(d_vals)
            offset = (idx_c - 1.5) * bw
            ax_dp.bar(px + offset, d_vals, width=bw, color=_WD_COND_COLORS[ck], edgecolor="#0f172a", linewidth=0.55, label=_WD_COND_LABELS[ck])
        d_lo = min(-0.08, min(all_d, default=0.0) - 0.06)
        d_hi = max(0.18, max(all_d, default=0.0) + 0.08)
        ax_dp.axhline(0.0, color="#334155", linewidth=1.0)
        ax_dp.set_xticks(px)
        ax_dp.set_xticklabels([w.title() for w in ofat_worlds], fontsize=8.4, fontweight="bold")
        ax_dp.set_ylim(d_lo, d_hi)
        ax_dp.set_ylabel("Probe Δ (ON − OFF)", fontsize=9.0, fontweight="bold")
        ax_dp.set_title("OFAT: Probe Metric Delta", fontsize=10.2, fontweight="bold", pad=8)
        ax_dp.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_dp.spines["top"].set_visible(False)
        ax_dp.spines["right"].set_visible(False)
        ax_dp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.2, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.4, fontweight="bold", y=0.98)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Standalone Base64 HTML Report
# ---------------------------------------------------------------------------


def _status_badge(status: Any) -> str:
    s = str(status)
    esc = html.escape(s)
    if s.upper() == "PASS":
        return f'<span class="badge pass">{esc}</span>'
    if s.upper() == "FAIL":
        return f'<span class="badge fail">{esc}</span>'
    return f'<span class="badge info">{esc}</span>'


def render_maze_ood_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, Path],
    out_path: str | Path,
) -> Path:
    """Render a standalone self-contained HTML report with 4 base64-embedded PNGs."""
    out = _ensure_parent(out_path)
    gates = _as_map(summary.get("gates"))
    mc = _as_map(summary.get("maze_corpus"))
    ood3 = _as_map(summary.get("three_world_ood"))
    fc = _as_map(summary.get("four_world_fault_closure"))
    wd = _as_map(summary.get("four_world_wd"))
    causal = _as_map(wd.get("causal_evaluation"))
    ofat = _as_map(summary.get("ofat_cond_ood_decay"))
    cmp_oo = _as_map(ofat.get("comparison_on_vs_off"))
    lowo_pw = _as_map(_as_map(_as_map(summary.get("r1_lowo_validation")).get("primary_k2")).get("per_world"))

    # 1. Gate Table
    gate_rows: list[str] = []
    for gk in ("R2-G1", "R2-G2", "R2-G3", "R2-G4", "R2-G5", "R2-G6"):
        if gk not in gates and gk != "R2-G6":
            continue
        gv = gates.get(gk, "N/A")
        det = _as_map(gates.get(f"{gk}_details"))
        det_str = "; ".join(f"{html.escape(str(k))}={_fmt(v, 4)}" for k, v in det.items() if not isinstance(v, (dict, list)))
        if not det_str and isinstance(det.get("per_world_matched_beats_controls"), Mapping):
            pw = det["per_world_matched_beats_controls"]
            det_str = ", ".join(f"{html.escape(str(k))}={_fmt(v)}" for k, v in pw.items())
        elif isinstance(det.get("per_world_matched_beats_controls"), Mapping):
            pw_s = ", ".join(f"{html.escape(str(k))}={_fmt(v)}" for k, v in det["per_world_matched_beats_controls"].items())
            det_str += f"; per_world=({pw_s})"
        gate_rows.append(f"<tr><td><strong>{gk}</strong></td><td>{_status_badge(gv)}</td><td><code>{det_str or '—'}</code></td></tr>")

    # 2. Maze 14-body Table
    maze_rows: list[str] = []
    for grp_lbl, items in (("Corpus", _as_list(mc.get("corpus_bodies"))), ("Unseen HO", _as_list(mc.get("unseen_holdout_bodies")))):
        for it_raw in items:
            it = _as_map(it_raw)
            g = _as_map(it.get("maze_geometry"))
            cg = _as_map(it.get("consensus_ghost"))
            raw_vals = [_to_float(v) for v in _as_map(it.get("raw_3view_gt_cal")).values()]
            null_vals = [_to_float(v) for v in _as_map(it.get("rewired_null_gt_cal")).values()]
            r_max = max((v for v in raw_vals if v is not None), default=None)
            n_max = max((v for v in null_vals if v is not None), default=None)
            vr_vals = [_to_float(v) for v in _as_map(it.get("val_r2")).values()]
            vr_min = min((v for v in vr_vals if v is not None), default=None)
            maze_rows.append(
                "<tr>"
                f"<td>{grp_lbl}</td>"
                f"<td><code>{html.escape(str(it.get('key', 'N/A')))}</code></td>"
                f"<td>{_fmt(it.get('braid_ratio'), 2)}</td>"
                f"<td>{_fmt(g.get('betti_1'), 0)}</td>"
                f"<td>{_fmt(g.get('mean_detour_ratio'), 3)}</td>"
                f"<td>{_fmt(cg.get('gt_maze_cal'), 4)}</td>"
                f"<td>{_fmt(r_max, 4)}</td>"
                f"<td>{_fmt(n_max, 4)}</td>"
                f"<td>{_fmt(cg.get('largest_component_ratio'), 2)}</td>"
                f"<td>{_fmt(vr_min, 4)}</td>"
                "</tr>"
            )

    # 3. Axis 1 / Axis 2 & LOWO Table
    auroc_d = _as_map(ood3.get("auroc"))
    pt_c = _as_map(ood3.get("phase_transition_curve"))
    bn3 = _as_map(ood3.get("broken_noise_diagnostics"))
    bn4 = _as_map(fc.get("broken_noise_22_after"))
    gt_sum = _as_map(ood3.get("maze_gt_summary"))
    gt_pairs = sorted(
        (bv, rv)
        for k, v in gt_sum.items()
        for bv, rv in [(_parse_regime_braid(k), _to_float(_as_map(v).get("atlas_ood_ratio")))]
        if bv is not None and rv is not None
    )
    rho_gt = _spearman_rho([p[0] for p in gt_pairs], [p[1] for p in gt_pairs]) if gt_pairs else None
    ood_kv_rows = [
        ("Axis 1 AUROC (Maze vs Known HO)", _fmt(auroc_d.get("axis1_ood_ratio_maze_vs_known_holdout"), 4)),
        ("Axis 2 AUROC (All Structured vs Null)", _fmt(auroc_d.get("axis2_all_structured_vs_rewired_null"), 4)),
        ("Axis 2 AUROC (Maze vs Null)", _fmt(auroc_d.get("axis2_maze_vs_rewired_null"), 4)),
        ("Phase Transition Spearman rho (GT Ref)", _fmt(rho_gt, 4)),
        ("Phase Transition Spearman rho (Learned k=2, all)", _fmt(pt_c.get("spearman_rho_all_corpus"), 4)),
        ("Phase Transition Spearman rho (Learned k=2, regime means)", _fmt(pt_c.get("spearman_rho_regime_means"), 4)),
        ("Broken Noise Rejection (3W)", f"{_fmt(bn3.get('n_broken_noise'), 0)}/{_fmt(bn3.get('n_total'), 0)} (max z={_fmt(bn3.get('max_struct_z_score'), 3)})"),
        ("Broken Noise Rejection (4W)", f"{_fmt(bn4.get('n_broken_noise'), 0)}/{_fmt(bn4.get('n_total'), 0)} (max z={_fmt(bn4.get('max_struct_z_score'), 3)})"),
    ]
    for wk, wval in sorted(lowo_pw.items()):
        wd_i = _as_map(wval)
        ood_kv_rows.append((f"R-1 LOWO ({html.escape(wk)})", f"AUROC={_fmt(wd_i.get('auroc_ood_ratio'), 4)}, pass={_fmt(wd_i.get('pass'))}"))
    ood_rows_html = "".join(f"<tr><td>{k}</td><td><code>{v}</code></td></tr>" for k, v in ood_kv_rows)

    # 4. Fault Closure Table
    fc_rows: list[str] = []
    for mkey, mval in sorted(_as_map(fc.get("unseen_maze_transitions")).items()):
        md = _as_map(mval)
        bf, af = _as_map(md.get("before_3world")), _as_map(md.get("after_4world"))
        fc_rows.append(
            "<tr>"
            f"<td><code>{html.escape(mkey)}</code></td>"
            f"<td>{_fmt(bf.get('atlas_ood_ratio'), 4)} ({html.escape(str(bf.get('closest_cluster', 'N/A')))}, {html.escape(str(bf.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(af.get('atlas_ood_ratio'), 4)} ({html.escape(str(af.get('closest_cluster', 'N/A')))}, {html.escape(str(af.get('quadrant', 'N/A')))})</td>"
            f"<td>{_fmt(bf.get('struct_z_score'), 2)}</td>"
            "</tr>"
        )
    kh_after = _as_map(fc.get("known_3world_holdout_after"))
    if kh_after:
        fc_rows.append(
            "<tr>"
            "<td><code>known_3world_holdout</code></td>"
            f"<td>{_fmt(_as_map(_as_map(ood3.get('quadrant_counts')).get('known_in_atlas_holdout')).get('known_in_atlas'), 0)}/{_fmt(kh_after.get('n_total'), 0)} known</td>"
            f"<td>{_fmt(kh_after.get('n_known_in_atlas'), 0)}/{_fmt(kh_after.get('n_total'), 0)} known</td>"
            "<td>—</td>"
            "</tr>"
        )

    # 5. 4-World WD Causal Table
    causal_rows: list[str] = []
    for wname in _WORLD_ORDER:
        conds = _as_map(_as_map(causal.get(wname)).get("conditions"))
        if not conds:
            continue
        m_key, m_lbl = _primary_probe_metric(conds)
        cells = []
        for ck, _ in _COND_ORDER:
            cm = _as_map(conds.get(ck))
            mv = cm.get(m_key)
            if isinstance(mv, Mapping):
                cells.append(f"<td>{_fmt_pm(mv.get('mean'), mv.get('std'), 4)}</td>")
            else:
                cells.append(f"<td>{_fmt(mv, 4)}</td>")
        m_l2_e = _as_map(conds.get("matched")).get("trunk_l2")
        m_l2_s = _fmt(m_l2_e.get("mean") if isinstance(m_l2_e, Mapping) else m_l2_e, 2)
        causal_rows.append(
            f"<tr><td><strong>{_WORLD_DISPLAY[wname]}</strong><br><span class='muted'>{m_lbl}</span></td>"
            + "".join(cells)
            + f"<td>{m_l2_s}</td></tr>"
        )

    # 6. OFAT Table
    ofat_rows: list[str] = []
    for wname in _WORLD_ORDER:
        wc = _as_map(cmp_oo.get(wname))
        for ck in _WD_COND_KEYS:
            if ck not in wc:
                continue
            ent = _as_map(wc.get(ck))
            ofat_rows.append(
                "<tr>"
                f"<td>{_WORLD_DISPLAY[wname]}</td>"
                f"<td><code>{ck}</code></td>"
                f"<td>{_fmt(ent.get('raw_rms_norm'), 3)}</td>"
                f"<td>{_fmt(ent.get('ood_gate_on'), 4)}</td>"
                f"<td>{_fmt(ent.get('weight_max_abs_diff'), 4)}</td>"
                f"<td>{_fmt_num(ent.get('probe_delta_on_minus_off'), 4, signed=True)}</td>"
                "</tr>"
            )

    # 7. Dynamic Caveats
    caveats = _build_dynamic_caveats(summary)
    caveat_html = "".join(
        f"<li><strong>{html.escape(head)}:</strong> {body}</li>"
        for head, body in caveats
    ) or "<li>No additional automated caveats triggered for this summary payload.</li>"

    # 8. Embed exact 4 PNG figures
    fig_order = [
        ("01_maze_geometry_and_consensus", "Figure 1 — World #4 Maze Geometry & 3-Body Consensus Validation"),
        ("02_two_axis_ood_and_phase_transition", "Figure 2 — Two-Axis OOD Fault Map, Phase Transition & R-1 LOWO"),
        ("03_four_world_fault_closure", "Figure 3 — 4-World Fault Closure Trajectory & Threshold Shifts"),
        ("04_four_world_wd_causal_and_ofat", "Figure 4 — 4-World Unified Weight Diffusion Causal Eval & OFAT"),
    ]
    fig_html_blocks: list[str] = []
    for key, cap in fig_order:
        p = Path(image_paths[key])
        b64 = _encode_png_base64(p)
        fig_html_blocks.append(
            f'<section class="card"><h2>{html.escape(cap)}</h2>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}" /></section>'
        )

    schema_ver = html.escape(str(summary.get("schema_version", "legacy/minimal")))
    created_at = html.escape(str(summary.get("created_at", "N/A")))
    elapsed = _fmt(summary.get("total_elapsed_sec"), 1)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — R2-C Maze OOD &amp; 4-World Weight Diffusion Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; line-height: 1.45; }}
  .wrap {{ max-width: 1460px; margin: 0 auto; padding: 24px; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #cbd5e1; font-size: 13px; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.05); }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 1000px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #fcfdff; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .badge.info {{ background: #e0f2fe; color: #075985; }}
  .muted {{ color: #64748b; font-size: 11px; font-weight: 400; }}
  .table-wrap {{ overflow-x: auto; }}
  img {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
  ul.caveats {{ margin: 6px 0 0 0; padding-left: 20px; font-size: 13px; }}
  ul.caveats li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — R2-C Maze OOD &amp; 4-World Weight Diffusion Observatory</h1>
    <div class="meta">Schema: {schema_ver} | Created: {created_at} | Elapsed: {elapsed} s | Read-Only Dynamic Render</div>
  </header>

  <section class="card">
    <h2>Gate Summary (R2-G1..R2-G6)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Gate</th><th>Status</th><th>Dynamic Details</th></tr></thead>
      <tbody>{"".join(gate_rows) or '<tr><td colspan="3">Gate entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Dynamic Scientific Caveats</h2>
    <ul class="caveats">{caveat_html}</ul>
  </section>

  {"".join(fig_html_blocks)}

  <div class="grid-2">
    <section class="card">
      <h2>Two-Axis OOD &amp; R-1 LOWO Summary</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>{ood_rows_html}</tbody>
      </table></div>
    </section>

    <section class="card">
      <h2>4-World Fault Closure Summary</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Target</th><th>Before (3W)</th><th>After (4W)</th><th>Struct Z</th></tr></thead>
        <tbody>{"".join(fc_rows) or '<tr><td colspan="4">Fault closure entries unavailable.</td></tr>'}</tbody>
      </table></div>
    </section>
  </div>

  <section class="card">
    <h2>World #4 Maze Bodies (Corpus + Unseen Holdouts)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Split</th><th>Key</th><th>braid</th><th>Betti-1</th><th>Detour</th><th>Consensus</th><th>max(Raw)</th><th>max(Null)</th><th>LCC</th><th>min val_r2</th></tr></thead>
      <tbody>{"".join(maze_rows) or '<tr><td colspan="10">Maze body entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>4-World Weight Diffusion Causal Evaluation (0-Grad)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>World / Metric</th><th>Random Init</th><th>Matched</th><th>Swapped</th><th>Rewired Deg</th><th>Rewired ER</th><th>Oracle</th><th>Matched L2</th></tr></thead>
      <tbody>{"".join(causal_rows) or '<tr><td colspan="8">Causal evaluation entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>OFAT Condition OOD Decay (ON vs OFF)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>World</th><th>Condition</th><th>Raw RMS</th><th>Gate (ON)</th><th>max |ΔW|</th><th>Probe Δ (ON−OFF)</th></tr></thead>
      <tbody>{"".join(ofat_rows) or '<tr><td colspan="6">OFAT entries unavailable.</td></tr>'}</tbody>
    </table></div>
  </section>
</div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Unified Orchestrator & CLI
# ---------------------------------------------------------------------------


def render_all_maze_ood_artifacts(
    summary: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate all 4 PNG figures and the single-file base64 HTML report in ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_paths = {
        "01_maze_geometry_and_consensus": plot_maze_geometry_and_consensus(
            summary, out_dir / "01_maze_geometry_and_consensus.png"
        ),
        "02_two_axis_ood_and_phase_transition": plot_two_axis_ood_and_phase_transition(
            summary, out_dir / "02_two_axis_ood_and_phase_transition.png"
        ),
        "03_four_world_fault_closure": plot_four_world_fault_closure(
            summary, out_dir / "03_four_world_fault_closure.png"
        ),
        "04_four_world_wd_causal_and_ofat": plot_four_world_wd_causal_and_ofat(
            summary, out_dir / "04_four_world_wd_causal_and_ofat.png"
        ),
    }
    report_path = render_maze_ood_html_report(summary, fig_paths, out_dir / "report.html")
    return {**fig_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and report.html from an existing exp10 summary.json (read-only)."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("artifacts/exp10_maze_ood/summary.json"),
        help="Path to existing summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp10_maze_ood"),
        help="Directory to write 4 PNGs and report.html.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    if not args.summary.is_file():
        raise FileNotFoundError(f"summary.json not found: {args.summary}")
    summary_payload = json.loads(args.summary.read_text(encoding="utf-8"))
    rendered = render_all_maze_ood_artifacts(summary_payload, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
