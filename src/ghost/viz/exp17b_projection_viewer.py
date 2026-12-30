"""Headless visualization and standalone HTML report builder for ``exp17b_ghost_projection_pilot``.

Renders 4 high-resolution (300 DPI) Okabe-Ito colorblind-safe figures and a
self-contained base64-embedded ``report.html`` strictly from ``summary.json``
(read-only).

Hard invariants (INV-1 / P-6):
- Forces ``matplotlib.use("Agg")`` before importing ``pyplot``.
- ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, ``torch``,
  ``transformers``, or ``ghost.probe``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- 100% dynamic data binding from ``summary.json`` (no hardcoded run numbers,
  model names, scenario IDs, or hardcoded verdict prose).
- Signed-zero normalization (``-0.000`` / ``-0.00`` never appear).
- Graceful fallback placeholders for minimal, legacy, or empty payloads.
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

_SERIES_COLORS: tuple[str, ...] = (
    _OI_BLUE,
    _OI_VERMILION,
    _OI_GREEN,
    _OI_PURPLE,
    _OI_ORANGE,
    _OI_SKY,
    _OI_SLATE,
)
_SERIES_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X")

_ACTIVE_POOL_ORDER: tuple[str, ...] = (
    "primary_state_normal",
    "secondary_qa_normal",
    "anomaly_state_corrupt",
    "anomaly_qa_cf",
)

_POOL_LABELS: dict[str, str] = {
    "primary_state_normal": "Primary State\n(Normal)",
    "secondary_qa_normal": "Secondary QA\n(Normal)",
    "anomaly_state_corrupt": "Anomaly State\n(Corrupt)",
    "anomaly_qa_cf": "Anomaly QA\n(Counterfactual)",
    "excluded_degenerate": "Excluded\n(Degenerate)",
}

_POOL_COLORS: dict[str, str] = {
    "primary_state_normal": _OI_BLUE,
    "secondary_qa_normal": _OI_GREEN,
    "anomaly_state_corrupt": _OI_VERMILION,
    "anomaly_qa_cf": _OI_ORANGE,
    "excluded_degenerate": _OI_SLATE,
}

_POOL_MARKERS: dict[str, str] = {
    "primary_state_normal": "o",
    "secondary_qa_normal": "s",
    "anomaly_state_corrupt": "^",
    "anomaly_qa_cf": "D",
    "excluded_degenerate": "x",
}


# ---------------------------------------------------------------------------
# Pure Helpers (Safe Parsing, Zero Normalization, Dynamic Extraction)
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


def _short_label(raw: str, max_len: int = 26) -> str:
    text = str(raw).replace("__", " / ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _format_float_key(val: float) -> str:
    return f"{float(val):g}"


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


def _get_gate_bundle(summary: Mapping[str, Any]) -> tuple[Mapping[str, Any], str, int, int, int]:
    """Return ``(gates_map, verdict, n_passed, n_total, n_scientific_passed)``."""
    g_root = _as_map(summary.get("gates"))
    gates_map = _as_map(g_root.get("gates"))
    verdict = str(g_root.get("verdict") or "N/A")
    n_passed = sum(1 for g in gates_map.values() if _as_map(g).get("passed") is True)
    n_total = len(gates_map)
    n_sci_raw = _to_int(g_root.get("n_scientific_gates_passed"))
    if n_sci_raw is None:
        n_sci_raw = sum(
            1
            for k, g in gates_map.items()
            if str(k) != "E17B-G1" and _as_map(g).get("passed") is True
        )
    return gates_map, verdict, n_passed, n_total, n_sci_raw


def _extract_observed_short(gate_entry: Mapping[str, Any]) -> str:
    obs = _as_map(gate_entry.get("observed"))
    if not obs:
        return "—"
    parts: list[str] = []
    for k, v in sorted(obs.items()):
        short_k = (
            str(k)
            .replace("p1_", "")
            .replace("p2_", "")
            .replace("p3_", "")
            .replace("p4_", "")
            .replace("primary_", "")
            .replace("_harmonic", "")
            .replace("_controlled", "_ctrl")
            .replace("normal_vs_corrupt_", "auroc_")
        )
        if isinstance(v, bool):
            parts.append(f"{short_k}={v}")
        elif isinstance(v, int):
            parts.append(f"{short_k}={v}")
        elif isinstance(v, float):
            parts.append(f"{short_k}={_fmt_num(v, 3)}")
        elif v is None:
            parts.append(f"{short_k}=N/A")
        else:
            parts.append(f"{short_k}={v}")
    return ", ".join(parts)


def _sorted_numeric_map(raw_map: Mapping[str, Any]) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
    for k, v in raw_map.items():
        xk = _to_float(k)
        yv = _to_float(v)
        if xk is not None and yv is not None:
            rows.append((xk, yv))
    rows.sort(key=lambda t: t[0])
    return rows


def _primary_or_all_scenarios(
    per_sc: Mapping[str, Any],
    preferred_pool: str = "primary_state_normal",
) -> tuple[list[Mapping[str, Any]], str]:
    prim: list[Mapping[str, Any]] = []
    all_items: list[Mapping[str, Any]] = []
    for raw in per_sc.values():
        entry = _as_map(raw)
        if not entry:
            continue
        all_items.append(entry)
        if str(entry.get("pool") or "") == preferred_pool:
            prim.append(entry)
    if prim:
        return prim, preferred_pool
    return all_items, "all_scenarios"


def _badge_html(passed: Any, true_label: str = "PASS", false_label: str = "FAIL") -> str:
    if passed is True:
        return f'<span class="badge pass">{html.escape(true_label)}</span>'
    if passed is False:
        return f'<span class="badge fail">{html.escape(false_label)}</span>'
    return '<span class="badge info">N/A</span>'


def _verdict_badge_html(verdict: str) -> str:
    v = str(verdict).upper()
    esc = html.escape(verdict)
    if v in ("STRONG_GO", "GO", "PASS"):
        return f'<span class="badge pass">{esc}</span>'
    if v in ("PARTIAL_GO",):
        return f'<span class="badge warn">{esc}</span>'
    if v in ("PIVOT", "INVALID", "NO_GO", "FAIL"):
        return f'<span class="badge fail">{esc}</span>'
    return f'<span class="badge info">{esc}</span>'


def _verdict_color(verdict: str) -> str:
    v = str(verdict).upper()
    if v in ("STRONG_GO", "GO", "PASS"):
        return _OI_GREEN
    if v in ("PARTIAL_GO",):
        return _OI_ORANGE
    if v in ("PIVOT", "INVALID", "NO_GO", "FAIL"):
        return _OI_VERMILION
    return _OI_SLATE


def _collect_p1_per_body_trajectories(
    p1_per_sc: Mapping[str, Any],
) -> tuple[dict[str, list[tuple[float, float]]], list[str], str]:
    entries, pool_used = _primary_or_all_scenarios(p1_per_sc)
    accum: dict[str, dict[float, list[float]]] = {}
    for sc in entries:
        pb = _as_map(sc.get("per_body"))
        for bid, bdata_raw in pb.items():
            bdata = _as_map(bdata_raw)
            by_d = _as_map(bdata.get("by_depth"))
            for dk, dentry_raw in by_d.items():
                dentry = _as_map(dentry_raw)
                dp = _to_float(dentry.get("depth_pct"))
                if dp is None:
                    dp = _to_float(dk)
                acc = _to_float(dentry.get("ridge_acc"))
                if dp is not None and acc is not None:
                    accum.setdefault(str(bid), {}).setdefault(dp, []).append(acc)

    bodies = sorted(accum.keys())
    trajs: dict[str, list[tuple[float, float]]] = {}
    for bid in bodies:
        pts = sorted((dp, float(np.mean(vals))) for dp, vals in accum[bid].items() if vals)
        trajs[bid] = pts
    return trajs, bodies, pool_used


def _collect_p3_per_body_primary(
    p3_per_sc: Mapping[str, Any],
    body_families: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str], str]:
    entries, pool_used = _primary_or_all_scenarios(p3_per_sc)
    metrics = (
        "unprojected_acc",
        "lomo_controlled_acc",
        "inductive_lomo_controlled_acc",
        "rewired_null_lomo_acc",
        "layer0_graph_lomo_acc",
        "self_controlled_acc",
    )
    accum: dict[str, dict[str, list[float]]] = {}
    cross_all: dict[str, list[bool]] = {}
    cross_any: dict[str, list[bool]] = {}
    donor_fams_map: dict[str, set[str]] = {}
    target_fam_map: dict[str, str] = {}

    for sc in entries:
        ptb = _as_map(sc.get("per_target_body"))
        for bid, b_raw in ptb.items():
            b = _as_map(b_raw)
            bid_s = str(bid)
            bucket = accum.setdefault(bid_s, {m: [] for m in metrics})
            for m in metrics:
                fv = _to_float(b.get(m))
                if fv is not None:
                    bucket[m].append(fv)
            if isinstance(b.get("all_donors_cross_family"), bool):
                cross_all.setdefault(bid_s, []).append(bool(b["all_donors_cross_family"]))
            if isinstance(b.get("any_donor_cross_family"), bool):
                cross_any.setdefault(bid_s, []).append(bool(b["any_donor_cross_family"]))
            if b.get("target_family") is not None:
                target_fam_map[bid_s] = str(b["target_family"])
            for df in _as_list(b.get("donor_families")):
                donor_fams_map.setdefault(bid_s, set()).add(str(df))

    bodies = sorted(accum.keys())
    out: dict[str, dict[str, Any]] = {}
    for bid in bodies:
        rec: dict[str, Any] = {}
        for m in metrics:
            vals = accum[bid][m]
            rec[m] = float(np.mean(vals)) if vals else None
        fam = target_fam_map.get(bid) or str(body_families.get(bid) or "")
        if cross_all.get(bid):
            is_all_cross = all(cross_all[bid])
            is_any_cross = any(cross_any.get(bid, [is_all_cross]))
            if is_all_cross:
                donor_tag = "all-cross-fam"
            elif is_any_cross:
                donor_tag = "mixed-fam"
            else:
                donor_tag = "same-fam"
        elif fam and donor_fams_map.get(bid):
            dfams = donor_fams_map[bid]
            if all(f != fam for f in dfams):
                donor_tag = "all-cross-fam"
            elif any(f != fam for f in dfams):
                donor_tag = "mixed-fam"
            else:
                donor_tag = "same-fam"
        else:
            donor_tag = fam if fam else ""
        rec["family"] = fam
        rec["donor_tag"] = donor_tag
        out[bid] = rec
    return out, bodies, pool_used


# ---------------------------------------------------------------------------
# Figure 1: Pillar 1 — Depth Readout Gap
# ---------------------------------------------------------------------------


def plot_pillar1_depth_readout_gap(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 1 depth Ridge trajectory per body (left) and cross-pool readout comparison (right)."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    p1 = _as_map(summary.get("pillar1_depth_readout"))
    p1_by_pool = _as_map(p1.get("by_pool"))
    p1_per_sc = _as_map(p1.get("per_scenario"))
    p1_prim = _as_map(p1_by_pool.get("primary_state_normal"))
    body_families = _as_map(summary.get("body_families"))
    ana_depth = _to_float(cfg.get("analysis_depth_pct"), 50.0) or 50.0
    l0_depth = _to_float(cfg.get("layer0_depth_pct"), 0.0) or 0.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.24, top=0.84, bottom=0.22, left=0.06, right=0.98)

    # ---- Left panel (A): Depth readout trajectory per body + mean ----
    body_trajs, bodies, pool_used = _collect_p1_per_body_trajectories(p1_per_sc)
    mean_rows = _sorted_numeric_map(_as_map(p1_prim.get("mean_by_depth")))

    if not body_trajs and not mean_rows:
        _draw_placeholder(
            ax_l,
            "(A) Depth Readout Trajectory (Ridge CV)",
            "No Pillar 1 depth trajectory data available in summary.json",
        )
    else:
        all_y: list[float] = []
        all_x: list[float] = []
        for idx, bid in enumerate(bodies):
            pts = body_trajs[bid]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_x.extend(xs)
            all_y.extend(ys)
            fam = str(body_families.get(bid) or "")
            lbl = f"{_short_label(bid, 18)} ({fam})" if fam else _short_label(bid, 20)
            ax_l.plot(
                xs,
                ys,
                linestyle="-",
                marker=_SERIES_MARKERS[idx % len(_SERIES_MARKERS)],
                linewidth=1.7,
                markersize=5.6,
                alpha=0.85,
                color=_SERIES_COLORS[idx % len(_SERIES_COLORS)],
                label=lbl,
                zorder=4,
            )

        if mean_rows:
            mxs = [p[0] for p in mean_rows]
            mys = [p[1] for p in mean_rows]
            all_x.extend(mxs)
            all_y.extend(mys)
            ax_l.plot(
                mxs,
                mys,
                linestyle="-",
                marker="o",
                linewidth=2.9,
                markersize=7.2,
                color=_OI_DARK,
                label="Mean Ridge CV",
                zorder=6,
            )

        native_val = _to_float(p1_prim.get("mean_native_llm_acc"))
        null_val = _to_float(p1_prim.get("mean_label_permuted_null_acc"))
        maj_val = _to_float(p1_prim.get("mean_majority_acc"))
        if native_val is not None:
            all_y.append(native_val)
            ax_l.axhline(
                native_val,
                color=_OI_VERMILION,
                linestyle="--",
                linewidth=1.6,
                label=f"Native LLM ({_fmt_num(native_val, 3)})",
                zorder=3,
            )
        if null_val is not None:
            all_y.append(null_val)
            ax_l.axhline(
                null_val,
                color=_OI_PURPLE,
                linestyle="-.",
                linewidth=1.4,
                label=f"Label Null ({_fmt_num(null_val, 3)})",
                zorder=2,
            )
        if maj_val is not None:
            all_y.append(maj_val)
            ax_l.axhline(
                maj_val,
                color=_OI_SLATE,
                linestyle=":",
                linewidth=1.4,
                label=f"Majority ({_fmt_num(maj_val, 3)})",
                zorder=2,
            )

        ax_l.axvline(ana_depth, color=_OI_BLUE, linestyle=":", linewidth=1.2, alpha=0.65, zorder=1)

        uniq_x = sorted(set(all_x))
        ax_l.set_xticks(uniq_x)
        ax_l.set_xticklabels([f"{_fmt_num(v, 0)}%" for v in uniq_x], fontsize=8.8)
        y_hi = max(all_y) if all_y else 1.0
        y_lo = min(0.0, min(all_y)) if all_y else 0.0
        ax_l.set_ylim(max(-0.02, y_lo - 0.04), min(1.08, max(y_hi + 0.14, 0.35)))

        gap_nat = _to_float(p1_prim.get("mean_gap_vs_native"))
        gap_d0 = _to_float(p1_prim.get("mean_gap_vs_d0"))
        d_ana_mean = _to_float(p1_prim.get("mean_analysis_depth_ridge_acc"))
        box_lines = [f"Analysis depth: {_fmt_num(ana_depth, 0)}%"]
        if d_ana_mean is not None:
            box_lines.append(f"Mean Ridge: {_fmt_num(d_ana_mean, 4)}")
        if gap_nat is not None:
            box_lines.append(f"Gap vs Native: {_fmt_num(gap_nat, 4, signed=True)}")
        if gap_d0 is not None:
            box_lines.append(f"Gap vs d{_fmt_num(l0_depth, 0)}: {_fmt_num(gap_d0, 4, signed=True)}")
        ax_l.text(
            0.98,
            0.97,
            "\n".join(box_lines),
            transform=ax_l.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            color=_OI_DARK,
            bbox={
                "boxstyle": "round,pad=0.36",
                "facecolor": "#f0f9ff",
                "edgecolor": _OI_BLUE,
                "linewidth": 0.9,
                "alpha": 0.94,
            },
            zorder=7,
        )

        ax_l.set_xlabel("Normalized Network Depth (%)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_ylabel("Held-Out Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        pool_note = "primary_state_normal" if pool_used == "primary_state_normal" else pool_used
        ax_l.set_title(
            f"(A) Ridge Readout Depth Trajectory ({pool_note})",
            fontsize=10.6,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            fontsize=7.5,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Cross-pool grouped bars ----
    avail_pools: list[tuple[str, Mapping[str, Any]]] = []
    for pname in _ACTIVE_POOL_ORDER:
        pmap = _as_map(p1_by_pool.get(pname))
        if (_to_int(pmap.get("n_scenarios"), 0) or 0) > 0:
            avail_pools.append((pname, pmap))

    if not avail_pools:
        _draw_placeholder(
            ax_r,
            "(B) Readout Comparison Across Scenario Pools",
            "No populated scenario pools in pillar1_depth_readout.by_pool",
        )
    else:
        xp = np.arange(len(avail_pools), dtype=np.float64)
        bw = 0.19
        series_defs = [
            (f"Layer-{_fmt_num(l0_depth, 0)} Ridge", "mean_layer0_ridge_acc", _OI_SKY),
            (f"Depth-{_fmt_num(ana_depth, 0)}% Ridge", "mean_analysis_depth_ridge_acc", _OI_BLUE),
            ("Native LLM", "mean_native_llm_acc", _OI_VERMILION),
            ("Majority Chance", "mean_majority_acc", _OI_SLATE),
        ]
        max_bar = 0.25
        for s_idx, (s_lbl, field, s_col) in enumerate(series_defs):
            off = (s_idx - 1.5) * bw
            raw_vals = [_to_float(pmap.get(field)) for _, pmap in avail_pools]
            heights = [v if v is not None else 0.0 for v in raw_vals]
            max_bar = max(max_bar, max(heights, default=0.0))
            bars = ax_r.bar(
                xp + off,
                heights,
                width=bw,
                color=s_col,
                edgecolor="#0f172a",
                linewidth=0.55,
                label=s_lbl,
                zorder=3,
            )
            for bar, rv in zip(bars, raw_vals):
                if rv is None:
                    continue
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(rv, 0.0) + 0.014,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold" if s_idx == 1 else "normal",
                    color=_OI_DARK,
                    rotation=90 if len(avail_pools) >= 3 else 0,
                    zorder=6,
                )

        tick_lbls = [
            f"{_POOL_LABELS.get(pname, pname)}\n(n={_to_int(pmap.get('n_scenarios'), 0)})"
            for pname, pmap in avail_pools
        ]
        ax_r.set_xticks(xp)
        ax_r.set_xticklabels(tick_lbls, fontsize=8.0)
        ax_r.set_ylim(0.0, min(1.18, max_bar + 0.22))
        ax_r.set_ylabel("Mean Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title(
            "(B) Readout vs Native LLM & Chance by Pool",
            fontsize=10.6,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            fontsize=7.8,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17b Pillar 1 — Depth Readout Gap vs Native Outputs & Layer-0  |  Verdict: {gate_str}"
        ),
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Pillar 2 — Pure Ghost Background Radiation Readout
# ---------------------------------------------------------------------------


def plot_pillar2_pure_ghost_background(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 2 pure-Ghost method comparison (left) and per-scenario scatter vs Rewired Null (right)."""
    out = _ensure_parent(out_path)
    p2 = _as_map(summary.get("pillar2_pure_ghost"))
    p2_by_pool = _as_map(p2.get("by_pool"))
    p2_per_sc = _as_map(p2.get("per_scenario"))
    p2_prim = _as_map(p2_by_pool.get("primary_state_normal"))
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.18, left=0.14, right=0.98)

    # ---- Left panel (A): Horizontal bar chart on primary_state_normal ----
    cond_specs: list[tuple[str, str, str]] = [
        ("Controlled Harmonic*", "mean_controlled_harmonic_acc", _OI_BLUE),
        ("Inductive Ctrl Harmonic", "mean_inductive_controlled_harmonic_acc", _OI_SKY),
        ("Controlled Eigenmap", "mean_controlled_eigenmap_acc", _OI_GREEN),
        ("Raw Harmonic", "mean_raw_harmonic_acc", _OI_ORANGE),
        ("Single-Body Ctrl", "mean_single_body_harmonic_acc", _OI_PURPLE),
        ("Layer-0 Graph", "mean_layer0_graph_harmonic_acc", _OI_VERMILION),
        ("Rewired Null", "mean_rewired_null_harmonic_acc", _OI_SLATE),
        ("Majority Chance", "mean_majority_acc", _OI_MUTED),
    ]
    bar_rows: list[tuple[str, float, str]] = []
    for lbl, field, col in cond_specs:
        val = _to_float(p2_prim.get(field))
        if val is not None:
            bar_rows.append((lbl, val, col))

    if not bar_rows:
        _draw_placeholder(
            ax_l,
            "(A) Pure-Ghost Graph-Only Readout (Primary Pool)",
            "No Pillar 2 primary_state_normal aggregate metrics available",
        )
    else:
        # Display top-to-bottom in exact spec order
        bar_rows_rev = list(reversed(bar_rows))
        yb = np.arange(len(bar_rows_rev), dtype=np.float64)
        vals = [r[1] for r in bar_rows_rev]
        lbls = [r[0] for r in bar_rows_rev]
        cols = [r[2] for r in bar_rows_rev]
        bars = ax_l.barh(
            yb,
            vals,
            height=0.64,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.6,
            zorder=3,
        )
        x_max = max(vals + [0.25])
        for bar, v, lbl in zip(bars, vals, lbls):
            ax_l.text(
                max(v, 0.0) + max(0.012, x_max * 0.018),
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(v, 4),
                ha="left",
                va="center",
                fontsize=7.8,
                fontweight="bold" if lbl.startswith("Controlled Harmonic") else "normal",
                color=_OI_DARK,
            )

        rew_v = _to_float(p2_prim.get("mean_rewired_null_harmonic_acc"))
        if rew_v is not None:
            ax_l.axvline(rew_v, color=_OI_SLATE, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

        n_collapsed = _to_int(p2_prim.get("n_controlled_collapsed"), 0) or 0
        n_prim = _to_int(p2_prim.get("n_scenarios"), 0) or 0
        if n_collapsed > 0:
            ax_l.text(
                0.98,
                0.96,
                f"Collapsed controlled graphs: {n_collapsed}/{n_prim}",
                transform=ax_l.transAxes,
                ha="right",
                va="top",
                fontsize=7.7,
                fontweight="bold",
                color=_OI_VERMILION,
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "#fef2f2",
                    "edgecolor": _OI_VERMILION,
                    "linewidth": 0.9,
                },
                zorder=6,
            )

        ax_l.set_yticks(yb)
        ax_l.set_yticklabels(lbls, fontsize=8.4)
        ax_l.set_xlim(0.0, min(1.14, x_max * 1.28 + 0.06))
        ax_l.set_xlabel("Held-Out Accuracy (Zero Raw H Features)", fontsize=9.6, fontweight="bold", labelpad=6)
        ax_l.set_title(
            f"(A) Pure-Ghost Readout Conditions (*primary; n={n_prim}, collapsed={n_collapsed})",
            fontsize=10.1,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)

    # ---- Right panel (B): Per-scenario scatter (Rewired Null vs Controlled Harmonic) ----
    pts_by_pool: dict[str, list[tuple[float, float, str]]] = {}
    for sid, raw in p2_per_sc.items():
        sc = _as_map(raw)
        xv = _to_float(sc.get("rewired_null_harmonic_acc"))
        yv = _to_float(sc.get("controlled_harmonic_acc"))
        if xv is None or yv is None:
            continue
        pname = str(sc.get("pool") or "unknown")
        pts_by_pool.setdefault(pname, []).append((xv, yv, str(sid)))

    if not pts_by_pool:
        _draw_placeholder(
            ax_r,
            "(B) Per-Scenario Controlled vs Rewired Null",
            "No per-scenario Pillar 2 coordinates available",
        )
    else:
        all_coords: list[float] = []
        ordered_pools = [p for p in _ACTIVE_POOL_ORDER if p in pts_by_pool] + sorted(
            p for p in pts_by_pool.keys() if p not in _ACTIVE_POOL_ORDER
        )
        for p_idx, pname in enumerate(ordered_pools):
            pts = pts_by_pool[pname]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_coords.extend(xs)
            all_coords.extend(ys)
            col = _POOL_COLORS.get(pname, _SERIES_COLORS[p_idx % len(_SERIES_COLORS)])
            mrk = _POOL_MARKERS.get(pname, _SERIES_MARKERS[p_idx % len(_SERIES_MARKERS)])
            lbl = f"{_POOL_LABELS.get(pname, pname).replace(chr(10), ' ')} (n={len(pts)})"
            ax_r.scatter(
                xs,
                ys,
                s=72,
                color=col,
                marker=mrk,
                edgecolor="#0f172a",
                linewidth=0.65,
                alpha=0.88,
                label=lbl,
                zorder=4 + (1 if pname == "primary_state_normal" else 0),
            )

        lo = max(0.0, min(all_coords) - 0.05)
        hi = min(1.05, max(all_coords) + 0.08)
        if hi - lo < 0.2:
            lo = max(0.0, lo - 0.05)
            hi = min(1.05, hi + 0.15)
        ax_r.plot([lo, hi], [lo, hi], linestyle="--", color=_OI_SLATE, linewidth=1.2, label="y = x (Null Parity)", zorder=2)
        ax_r.set_xlim(lo, hi)
        ax_r.set_ylim(lo, hi)

        gain_null = _to_float(p2_prim.get("mean_gain_vs_rewired_null_harmonic"))
        gain_l0 = _to_float(p2_prim.get("mean_gain_vs_layer0_harmonic"))
        box_lines = ["Primary Pool Mean Gain:"]
        box_lines.append(f"vs Rewired Null: {_fmt_num(gain_null, 4, signed=True)}")
        box_lines.append(f"vs Layer-0 Graph: {_fmt_num(gain_l0, 4, signed=True)}")
        ax_r.text(
            0.03,
            0.97,
            "\n".join(box_lines),
            transform=ax_r.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            color=_OI_DARK,
            bbox={
                "boxstyle": "round,pad=0.36",
                "facecolor": "#f0fdf4",
                "edgecolor": _OI_GREEN,
                "linewidth": 0.9,
                "alpha": 0.94,
            },
            zorder=7,
        )

        ax_r.set_xlabel("Rewired Null Harmonic Accuracy", fontsize=9.6, fontweight="bold", labelpad=6)
        ax_r.set_ylabel("Controlled Ghost Harmonic Accuracy", fontsize=9.6, fontweight="bold", labelpad=6)
        ax_r.set_title(
            "(B) Per-Scenario Pure-Ghost Gain vs Rewired Null",
            fontsize=10.4,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=7.5,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17b Pillar 2 — Pure-Ghost Background Radiation Readout  |  Verdict: {gate_str}"
        ),
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Pillar 3 — LOMO Cross-Architecture Spectral Projection
# ---------------------------------------------------------------------------


def plot_pillar3_lomo_spectral_projection(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 3 lambda sweep on primary pool (left) and per-target-body breakdown (right)."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    p3 = _as_map(summary.get("pillar3_lomo_projection"))
    p3_by_pool = _as_map(p3.get("by_pool"))
    p3_per_sc = _as_map(p3.get("per_scenario"))
    p3_prim = _as_map(p3_by_pool.get("primary_state_normal"))
    body_families = _as_map(summary.get("body_families"))
    lam_def = _to_float(cfg.get("lomo_default_lambda"), 1.0) or 1.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 6.5), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.24, top=0.84, bottom=0.22, left=0.06, right=0.98)

    # ---- Left panel (A): mean_lambda_sweep curve + pre-registered default lambda controls ----
    sweep_rows = _sorted_numeric_map(_as_map(p3_prim.get("mean_lambda_sweep")))
    if not sweep_rows:
        _draw_placeholder(
            ax_l,
            "(A) LOMO Spectral Projection Lambda Sweep",
            "No Pillar 3 primary_state_normal lambda sweep data available",
        )
    else:
        lams = [r[0] for r in sweep_rows]
        accs = [r[1] for r in sweep_rows]
        all_y = list(accs)

        ax_l.plot(
            lams,
            accs,
            linestyle="-",
            marker="o",
            linewidth=2.6,
            markersize=7.0,
            color=_OI_BLUE,
            label="LOMO Controlled Sweep",
            zorder=5,
        )
        ax_l.axvline(
            lam_def,
            color=_OI_DARK,
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            label=f"Pre-reg λ={_format_float_key(lam_def)}",
            zorder=2,
        )

        # Horizontal reference markers / lines at pre-registered default lambda
        unproj_v = _to_float(p3_prim.get("mean_unprojected_acc"))
        self_v = _to_float(p3_prim.get("mean_self_controlled_acc"))
        l0_v = _to_float(p3_prim.get("mean_layer0_graph_lomo_acc"))
        null_v = _to_float(p3_prim.get("mean_rewired_null_lomo_acc"))
        ind_v = _to_float(p3_prim.get("mean_inductive_lomo_controlled_acc"))
        lomo_v = _to_float(p3_prim.get("mean_lomo_controlled_acc"))

        if unproj_v is not None:
            all_y.append(unproj_v)
            ax_l.axhline(
                unproj_v,
                color=_OI_SLATE,
                linestyle=":",
                linewidth=1.5,
                label=f"Unprojected λ=0 ({_fmt_num(unproj_v, 4)})",
                zorder=3,
            )

        ref_markers: list[tuple[str, float | None, str, str]] = [
            ("Self Ctrl", self_v, _OI_GREEN, "s"),
            ("Inductive LOMO", ind_v, _OI_SKY, "D"),
            ("Layer-0 Donor", l0_v, _OI_ORANGE, "^"),
            ("Rewired Null LOMO", null_v, _OI_VERMILION, "X"),
        ]
        for r_lbl, r_val, r_col, r_mrk in ref_markers:
            if r_val is None:
                continue
            all_y.append(r_val)
            ax_l.scatter(
                [lam_def],
                [r_val],
                s=76,
                color=r_col,
                marker=r_mrk,
                edgecolor="#0f172a",
                linewidth=0.7,
                label=f"{r_lbl} @λ={_format_float_key(lam_def)} ({_fmt_num(r_val, 4)})",
                zorder=6,
            )

        if lomo_v is not None:
            ax_l.scatter(
                [lam_def],
                [lomo_v],
                s=135,
                facecolors="none",
                edgecolors=_OI_BLUE,
                linewidths=2.0,
                zorder=7,
            )

        y_min = min(all_y)
        y_max = max(all_y)
        span = max(0.06, y_max - y_min)
        ax_l.set_ylim(max(0.0, y_min - 0.16 * span), min(1.05, y_max + 0.24 * span))
        ax_l.set_xticks(lams)
        ax_l.set_xticklabels([_format_float_key(v) for v in lams], fontsize=8.4)

        g_unp = _to_float(p3_prim.get("mean_gain_vs_unprojected"))
        g_null = _to_float(p3_prim.get("mean_gain_vs_rewired_null"))
        g_l0 = _to_float(p3_prim.get("mean_gain_vs_layer0"))
        note_lines = [f"LOMO @ λ={_format_float_key(lam_def)}: {_fmt_num(lomo_v, 4)}"]
        note_lines.append(f"Δ vs Unproj: {_fmt_num(g_unp, 4, signed=True)}")
        note_lines.append(f"Δ vs Null: {_fmt_num(g_null, 4, signed=True)}")
        note_lines.append(f"Δ vs Layer-0: {_fmt_num(g_l0, 4, signed=True)}")
        ax_l.text(
            0.98,
            0.97,
            "\n".join(note_lines),
            transform=ax_l.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color=_OI_DARK,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#f0f9ff",
                "edgecolor": _OI_BLUE,
                "linewidth": 0.9,
                "alpha": 0.94,
            },
            zorder=8,
        )

        ax_l.set_xlabel("Spectral Smoothing Strength λ", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_ylabel("Held-Out Ridge Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title(
            "(A) LOMO Spectral Projection Sweep (primary_state_normal)",
            fontsize=10.4,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            fontsize=7.3,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Per-target-body grouped bar breakdown ----
    per_body_p3, bodies, pool_used = _collect_p3_per_body_primary(p3_per_sc, body_families)
    if not bodies:
        _draw_placeholder(
            ax_r,
            "(B) Per-Target-Body LOMO Breakdown",
            "No per-target-body Pillar 3 records available in summary.json",
        )
    else:
        xb = np.arange(len(bodies), dtype=np.float64)
        bw = 0.16
        bar_series = [
            ("Unprojected", "unprojected_acc", _OI_SLATE),
            ("LOMO Ctrl", "lomo_controlled_acc", _OI_BLUE),
            ("Inductive LOMO", "inductive_lomo_controlled_acc", _OI_SKY),
            ("Rewired Null", "rewired_null_lomo_acc", _OI_VERMILION),
            ("Layer-0 Donor", "layer0_graph_lomo_acc", _OI_ORANGE),
        ]
        max_h = 0.25
        for s_idx, (s_lbl, field, s_col) in enumerate(bar_series):
            off = (s_idx - 2.0) * bw
            raw_vals = [_to_float(per_body_p3[b].get(field)) for b in bodies]
            heights = [v if v is not None else 0.0 for v in raw_vals]
            max_h = max(max_h, max(heights, default=0.0))
            bars = ax_r.bar(
                xb + off,
                heights,
                width=bw,
                color=s_col,
                edgecolor="#0f172a",
                linewidth=0.5,
                label=s_lbl,
                zorder=3,
            )
            for bar, rv in zip(bars, raw_vals):
                if rv is None:
                    continue
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(rv, 0.0) + 0.012,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    fontweight="bold" if s_idx == 1 else "normal",
                    color=_OI_DARK,
                    rotation=90,
                    zorder=6,
                )

        tick_lbls: list[str] = []
        for bid in bodies:
            fam = str(per_body_p3[bid].get("family") or "")
            dtag = str(per_body_p3[bid].get("donor_tag") or "")
            line1 = _short_label(bid, 18)
            line2_parts = [p for p in (fam, dtag) if p]
            line2 = f"({' / '.join(line2_parts)})" if line2_parts else ""
            tick_lbls.append(f"{line1}\n{line2}" if line2 else line1)

        ax_r.set_xticks(xb)
        ax_r.set_xticklabels(tick_lbls, fontsize=7.9)
        ax_r.set_ylim(0.0, min(1.18, max_h + 0.22))
        ax_r.set_ylabel("Mean Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title(
            f"(B) Per-Target-Body Breakdown @ λ={_format_float_key(lam_def)} ({pool_used})",
            fontsize=10.3,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            fontsize=7.5,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17b Pillar 3 — Cross-Architecture LOMO 0-Backprop Spectral Projection  |  Verdict: {gate_str}"
        ),
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Pillar 4 — Sheaf Action Generalization & E17B-G1..G5 Gate Scorecard
# ---------------------------------------------------------------------------


def plot_pillar4_sheaf_and_gates(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 4 held-out sheaf cosine (left) and E17B-G1..G5 gate scorecard (right)."""
    out = _ensure_parent(out_path)
    p4 = _as_map(summary.get("pillar4_sheaf_generalization"))
    p4_norm = _as_map(p4.get("normal_summary"))
    p4_corr = _as_map(p4.get("corrupt_summary"))
    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 6.6), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.20, top=0.84, bottom=0.16, left=0.06, right=0.98)

    # ---- Left panel (A): Normal vs Corrupt Sheaf Cosine Comparison ----
    cond_defs = [
        ("Sheaf\nOrthogonal", "sheaf_orthogonal_cosine"),
        ("Translation\nOnly", "translation_only_cosine"),
        ("Raw\nIdentity", "raw_identity_cosine"),
        ("Rewired\nAction Null", "rewired_action_null_cosine"),
    ]
    norm_vals = [_to_float(p4_norm.get(f)) for _, f in cond_defs]
    corr_vals = [_to_float(p4_corr.get(f)) for _, f in cond_defs]
    has_p4 = any(v is not None for v in norm_vals + corr_vals)

    if not has_p4:
        _draw_placeholder(
            ax_l,
            "(A) Pillar 4 — Held-Out Sheaf Action Generalization",
            "No Pillar 4 normal_summary / corrupt_summary metrics available",
        )
    else:
        xc = np.arange(len(cond_defs), dtype=np.float64)
        bw = 0.34
        n_h = [v if v is not None else 0.0 for v in norm_vals]
        c_h = [v if v is not None else 0.0 for v in corr_vals]
        n_norm_sc = _to_int(p4.get("n_primary_state_normal"), 0) or 0
        n_corr_sc = _to_int(p4.get("n_anomaly_state_corrupt"), 0) or 0

        b_norm = ax_l.bar(
            xc - bw / 2.0,
            n_h,
            width=bw,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.6,
            label=f"Normal Primary (n={n_norm_sc})",
            zorder=3,
        )
        b_corr = ax_l.bar(
            xc + bw / 2.0,
            c_h,
            width=bw,
            color=_OI_VERMILION,
            edgecolor="#0f172a",
            linewidth=0.6,
            label=f"Corrupt Anomaly (n={n_corr_sc})",
            zorder=3,
        )

        finite_all = [v for v in (norm_vals + corr_vals) if v is not None]
        y_min = min(0.0, min(finite_all, default=0.0))
        y_max = max(0.35, max(finite_all, default=0.35))
        y_span = max(0.35, y_max - y_min)
        pad = 0.025 * y_span

        for bars_grp, raw_grp, bold_first in ((b_norm, norm_vals, True), (b_corr, corr_vals, False)):
            for idx_b, (bar, rv) in enumerate(zip(bars_grp, raw_grp)):
                if rv is None:
                    continue
                if rv >= 0.0:
                    ty = rv + pad
                    va = "bottom"
                else:
                    ty = rv - pad
                    va = "top"
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    ty,
                    _fmt_num(rv, 3),
                    ha="center",
                    va=va,
                    fontsize=7.4,
                    fontweight="bold" if (bold_first and idx_b == 0) else "normal",
                    color=_OI_DARK,
                    zorder=6,
                )

        ax_l.axhline(0.0, color=_OI_DARK, linewidth=0.8, alpha=0.6, zorder=2)

        auroc = _to_float(p4.get("normal_vs_corrupt_auroc"))
        edge_cov = _to_float(p4.get("min_train_edge_coverage"))
        delta_tr = _to_float(p4_norm.get("delta_vs_translation_cosine"))
        nn_norm = _to_float(p4_norm.get("sheaf_orthogonal_nn_top1_acc"))
        nn_corr = _to_float(p4_corr.get("sheaf_orthogonal_nn_top1_acc"))
        ann_lines = [
            f"Normal vs Corrupt AUROC: {_fmt_num(auroc, 4)}",
            f"min train_edge_cov: {_fmt_num(edge_cov, 4)}",
            f"Δ vs Translation (Normal): {_fmt_num(delta_tr, 4, signed=True)}",
            f"NN Top-1 (Norm / Corr): {_fmt_num(nn_norm, 3)} / {_fmt_num(nn_corr, 3)}",
        ]
        ax_l.text(
            0.98,
            0.97,
            "\n".join(ann_lines),
            transform=ax_l.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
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

        ax_l.set_ylim(y_min - (0.14 * y_span if y_min < 0.0 else 0.03), y_max + 0.34 * y_span)
        ax_l.set_xticks(xc)
        ax_l.set_xticklabels([c[0] for c in cond_defs], fontsize=8.5, fontweight="bold")
        ax_l.set_ylabel("Held-Out Mean Cosine Similarity", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title(
            "(A) Pillar 4 — Held-Out Sheaf Action Transport Cosine",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper left",
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
        )

    # ---- Right panel (B): Visual Pre-Registered E17B-G1..G5 Gate Scorecard ----
    ax_r.set_xlim(0.0, 1.0)
    ax_r.set_ylim(0.0, 1.0)
    ax_r.axis("off")

    if not gates_map:
        _draw_placeholder(
            ax_r,
            "(B) Pre-Registered Gate Scorecard (E17B-G1..G5)",
            "No gates evaluation payload found in summary.json",
        )
    else:
        ax_r.set_title(
            "(B) Pre-Registered Gate Scorecard (E17B-G1..G5)",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )

        # Verdict banner at top of scorecard
        v_col = _verdict_color(verdict)
        banner = mpatches.FancyBboxPatch(
            (0.01, 0.875),
            0.98,
            0.105,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=v_col,
            edgecolor="none",
        )
        ax_r.add_patch(banner)
        ax_r.text(
            0.50,
            0.928,
            f"VERDICT: {verdict}   |   Passed: {n_pass}/{n_tot}   (Scientific G2..G5: {n_sci}/4)",
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="white",
        )

        gate_keys = sorted(gates_map.keys())
        n_g = len(gate_keys)
        avail_h = 0.83
        gap = 0.016
        row_h = min(0.155, (avail_h - gap * max(n_g - 1, 0)) / max(n_g, 1))
        y_top_start = 0.845

        for idx, gk in enumerate(gate_keys):
            ge = _as_map(gates_map[gk])
            passed = ge.get("passed")
            y_top = y_top_start - idx * (row_h + gap)
            y_bot = y_top - row_h

            bg = "#f0fdf4" if passed is True else ("#fef2f2" if passed is False else "#f8fafc")
            ec = _OI_GREEN if passed is True else (_OI_VERMILION if passed is False else _OI_MUTED)
            b_bg = _OI_GREEN if passed is True else (_OI_VERMILION if passed is False else _OI_SLATE)
            b_txt = "PASS" if passed is True else ("FAIL" if passed is False else "N/A")

            card = mpatches.FancyBboxPatch(
                (0.01, y_bot),
                0.98,
                row_h,
                boxstyle="round,pad=0.006,rounding_size=0.014",
                facecolor=bg,
                edgecolor=ec,
                linewidth=1.0,
            )
            ax_r.add_patch(card)

            badge = mpatches.FancyBboxPatch(
                (0.024, y_bot + row_h * 0.25),
                0.095,
                row_h * 0.50,
                boxstyle="round,pad=0.004,rounding_size=0.010",
                facecolor=b_bg,
                edgecolor="none",
            )
            ax_r.add_patch(badge)
            ax_r.text(
                0.0715,
                y_bot + row_h * 0.50,
                b_txt,
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="white",
            )

            ax_r.text(
                0.140,
                y_bot + row_h * 0.74,
                str(gk),
                ha="left",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=_OI_DARK,
            )
            gname = _short_label(str(ge.get("name") or ""), 52)
            ax_r.text(
                0.275,
                y_bot + row_h * 0.74,
                gname,
                ha="left",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#334155",
            )

            obs_str = _clean_text_zero(_extract_observed_short(ge))
            crit_str = _short_label(str(ge.get("criterion") or ""), 84)
            if len(obs_str) > 84:
                split_at = obs_str.rfind(", ", 0, 84)
                if split_at == -1:
                    split_at = 84
                obs_disp = f"{obs_str[:split_at]}\n{_short_label(obs_str[split_at + 2 :], 84)}"
                ax_r.text(
                    0.140,
                    y_bot + row_h * 0.42,
                    obs_disp,
                    ha="left",
                    va="center",
                    fontsize=5.6,
                    color="#1e293b",
                    family="monospace",
                )
                ax_r.text(
                    0.140,
                    y_bot + row_h * 0.13,
                    f"Rule: {crit_str}",
                    ha="left",
                    va="center",
                    fontsize=5.6,
                    color="#64748b",
                )
            else:
                ax_r.text(
                    0.140,
                    y_bot + row_h * 0.46,
                    obs_str,
                    ha="left",
                    va="center",
                    fontsize=6.1,
                    color="#1e293b",
                    family="monospace",
                )
                ax_r.text(
                    0.140,
                    y_bot + row_h * 0.18,
                    f"Rule: {crit_str}",
                    ha="left",
                    va="center",
                    fontsize=5.9,
                    color="#64748b",
                )

    fig.suptitle(
        _clean_text_zero(
            f"exp17b Pillar 4 & Pre-Registered Gate Evaluation  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Dynamic Caveats & Standalone Base64-Embedded HTML Report
# ---------------------------------------------------------------------------


def _build_dynamic_caveats(summary: Mapping[str, Any]) -> list[tuple[str, str]]:
    caveats: list[tuple[str, str]] = []
    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)
    failed = [gk for gk in sorted(gates_map.keys()) if _as_map(gates_map[gk]).get("passed") is False]
    if failed:
        for gk in failed:
            ge = _as_map(gates_map[gk])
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
                f"Gate Verdict: {verdict} ({n_pass}/{n_tot}, scientific={n_sci}/4)",
                "All recorded pre-registered gates passed in this summary.json.",
            )
        )

    p2_prim = _as_map(_as_map(_as_map(summary.get("pillar2_pure_ghost")).get("by_pool")).get("primary_state_normal"))
    n_coll = _to_int(p2_prim.get("n_controlled_collapsed"), 0) or 0
    if n_coll > 0:
        n_prim = _to_int(p2_prim.get("n_scenarios"), 0) or 0
        caveats.append(
            (
                "Collapsed Controlled Graphs Detected",
                f"{n_coll}/{n_prim} scenarios in primary_state_normal had collapsed controlled consensus graphs.",
            )
        )

    pool_sum = _as_map(summary.get("pool_summary"))
    counts = _as_map(pool_sum.get("counts"))
    n_excl = _to_int(counts.get("excluded_degenerate"), 0) or 0
    if n_excl > 0:
        caveats.append(
            (
                "Excluded Degenerate Scenarios",
                f"{n_excl} scenarios were routed to excluded_degenerate by target-cardinality hygiene.",
            )
        )

    if not caveats:
        caveats.append(
            (
                "Minimal Payload Notice",
                "Some diagnostic sections were absent in this summary.json; rendered with graceful fallbacks.",
            )
        )
    return caveats


def render_exp17b_projection_html_report(
    summary: Mapping[str, Any],
    image_paths: Mapping[str, str | Path],
    out_path: str | Path,
) -> Path:
    """Render standalone base64-embedded HTML report strictly from ``summary.json``."""
    out = _ensure_parent(out_path)
    cfg = _as_map(summary.get("config"))
    pool_sum = _as_map(summary.get("pool_summary"))
    pool_counts = _as_map(pool_sum.get("counts"))
    pool_sc_ids = _as_map(pool_sum.get("scenario_ids_by_pool"))
    body_families = _as_map(summary.get("body_families"))
    models_meta = _as_map(summary.get("source_models_metadata"))

    p1 = _as_map(summary.get("pillar1_depth_readout"))
    p1_by_pool = _as_map(p1.get("by_pool"))
    p1_prim = _as_map(p1_by_pool.get("primary_state_normal"))
    p1_per_sc = _as_map(p1.get("per_scenario"))

    p2 = _as_map(summary.get("pillar2_pure_ghost"))
    p2_by_pool = _as_map(p2.get("by_pool"))
    p2_prim = _as_map(p2_by_pool.get("primary_state_normal"))

    p3 = _as_map(summary.get("pillar3_lomo_projection"))
    p3_by_pool = _as_map(p3.get("by_pool"))
    p3_prim = _as_map(p3_by_pool.get("primary_state_normal"))
    p3_per_sc = _as_map(p3.get("per_scenario"))

    p4 = _as_map(summary.get("pillar4_sheaf_generalization"))
    p4_norm = _as_map(p4.get("normal_summary"))
    p4_corr = _as_map(p4.get("corrupt_summary"))

    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)
    ana_depth = _to_float(cfg.get("analysis_depth_pct"), 50.0) or 50.0
    lam_def = _to_float(cfg.get("lomo_default_lambda"), 1.0) or 1.0

    # KPI cards
    kpi_cards = [
        (
            "Pre-Registered Verdict",
            _verdict_badge_html(verdict),
            f"{n_pass}/{n_tot} gates passed (scientific G2..G5: {n_sci}/4)",
        ),
        (
            f"Pillar 1: d{_fmt_num(ana_depth, 0)} Ridge",
            _fmt_num(p1_prim.get("mean_analysis_depth_ridge_acc"), 4),
            f"Gap vs Native {_fmt_num(p1_prim.get('mean_gap_vs_native'), 4, signed=True)} | vs d0 {_fmt_num(p1_prim.get('mean_gap_vs_d0'), 4, signed=True)}",
        ),
        (
            "Pillar 2: Pure Ghost",
            _fmt_num(p2_prim.get("mean_controlled_harmonic_acc"), 4),
            f"vs Null {_fmt_num(p2_prim.get('mean_gain_vs_rewired_null_harmonic'), 4, signed=True)} | Ind {_fmt_num(p2_prim.get('mean_inductive_controlled_harmonic_acc'), 4)}",
        ),
        (
            f"Pillar 3: LOMO (λ={_format_float_key(lam_def)})",
            _fmt_num(p3_prim.get("mean_lomo_controlled_acc"), 4),
            f"vs Unproj {_fmt_num(p3_prim.get('mean_gain_vs_unprojected'), 4, signed=True)} | vs Null {_fmt_num(p3_prim.get('mean_gain_vs_rewired_null'), 4, signed=True)}",
        ),
        (
            "Pillar 4: Sheaf Transport",
            _fmt_num(p4_norm.get("sheaf_orthogonal_cosine"), 4),
            f"Corrupt {_fmt_num(p4_corr.get('sheaf_orthogonal_cosine'), 4)} | AUROC {_fmt_num(p4.get('normal_vs_corrupt_auroc'), 4)}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    # Gate table
    gate_rows: list[str] = []
    for gk in sorted(gates_map.keys()):
        ge = _as_map(gates_map[gk])
        gate_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(gk))}</strong></td>"
            f"<td>{html.escape(str(ge.get('name') or 'N/A'))}</td>"
            f"<td>{_badge_html(ge.get('passed'))}</td>"
            f"<td><code>{html.escape(_extract_observed_short(ge))}</code></td>"
            f"<td>{html.escape(str(ge.get('criterion') or 'N/A'))}</td>"
            "</tr>"
        )

    # Pool hygiene table
    pool_rows: list[str] = []
    all_pool_keys = list(_ACTIVE_POOL_ORDER) + ["excluded_degenerate"]
    extra_pool_keys = [k for k in sorted(pool_counts.keys()) if k not in all_pool_keys]
    for pname in all_pool_keys + extra_pool_keys:
        if pname not in pool_counts and pname not in pool_sc_ids:
            continue
        cnt = _to_int(pool_counts.get(pname), 0) or 0
        sids = _as_list(pool_sc_ids.get(pname))
        preview = ", ".join(str(s) for s in sids[:4]) + (f", … (+{len(sids) - 4})" if len(sids) > 4 else "")
        pool_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pname)}</code></td>"
            f"<td>{cnt}</td>"
            f"<td><code>{html.escape(preview or '—')}</code></td>"
            "</tr>"
        )

    # Source models table
    body_ids = [str(b) for b in _as_list(summary.get("body_ids"))]
    if not body_ids and models_meta:
        body_ids = sorted(str(k) for k in models_meta.keys())
    model_rows: list[str] = []
    for bid in body_ids:
        mm = _as_map(models_meta.get(bid))
        model_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{html.escape(str(mm.get('family') or body_families.get(bid) or 'N/A'))}</td>"
            f"<td>{_fmt(mm.get('hidden_dim'))}</td>"
            f"<td>{_fmt(mm.get('n_layers'))}</td>"
            f"<td><code>{html.escape(str(mm.get('hf_model_id') or 'N/A'))}</code></td>"
            "</tr>"
        )

    # Pillar 1 table by pool
    p1_rows: list[str] = []
    for pname in _ACTIVE_POOL_ORDER:
        pm = _as_map(p1_by_pool.get(pname))
        if (_to_int(pm.get("n_scenarios"), 0) or 0) <= 0:
            continue
        p1_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pname)}</code></td>"
            f"<td>{_fmt(pm.get('n_scenarios'))}</td>"
            f"<td>{_fmt_num(pm.get('mean_layer0_ridge_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_analysis_depth_ridge_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_native_llm_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_gap_vs_native'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(pm.get('mean_gap_vs_d0'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(pm.get('mean_label_permuted_null_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_majority_acc'), 4)}</td>"
            "</tr>"
        )

    # Pillar 1 per-body table on primary pool
    p1_entries, _ = _primary_or_all_scenarios(p1_per_sc)
    p1_body_acc: dict[str, dict[str, list[float]]] = {}
    for sc in p1_entries:
        for bid, b_raw in _as_map(sc.get("per_body")).items():
            b = _as_map(b_raw)
            bucket = p1_body_acc.setdefault(
                str(bid),
                {"ana": [], "l0": [], "nat": [], "null": [], "g_nat": [], "g_d0": []},
            )
            for k, field in (
                ("ana", "analysis_depth_ridge_acc"),
                ("l0", "layer0_ridge_acc"),
                ("nat", "native_llm_acc"),
                ("null", "label_permuted_null_acc"),
                ("g_nat", "gap_vs_native"),
                ("g_d0", "gap_vs_d0"),
            ):
                fv = _to_float(b.get(field))
                if fv is not None:
                    bucket[k].append(fv)

    def _mean_or_na(vals: list[float], *, signed: bool = False) -> str:
        if not vals:
            return "N/A"
        return _fmt_num(float(np.mean(vals)), 4, signed=signed)

    p1_body_rows: list[str] = []
    for bid in sorted(p1_body_acc.keys()):
        bk = p1_body_acc[bid]
        p1_body_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{html.escape(str(body_families.get(bid) or 'N/A'))}</td>"
            f"<td>{_mean_or_na(bk['l0'])}</td>"
            f"<td>{_mean_or_na(bk['ana'])}</td>"
            f"<td>{_mean_or_na(bk['nat'])}</td>"
            f"<td>{_mean_or_na(bk['g_nat'], signed=True)}</td>"
            f"<td>{_mean_or_na(bk['g_d0'], signed=True)}</td>"
            f"<td>{_mean_or_na(bk['null'])}</td>"
            "</tr>"
        )

    # Pillar 2 table by pool
    p2_rows: list[str] = []
    for pname in _ACTIVE_POOL_ORDER:
        pm = _as_map(p2_by_pool.get(pname))
        if (_to_int(pm.get("n_scenarios"), 0) or 0) <= 0:
            continue
        p2_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pname)}</code></td>"
            f"<td>{_fmt(pm.get('n_scenarios'))}</td>"
            f"<td>{_fmt_num(pm.get('mean_controlled_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_inductive_controlled_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_controlled_eigenmap_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_raw_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_single_body_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_layer0_graph_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_rewired_null_harmonic_acc'), 4)}</td>"
            f"<td>{_fmt(pm.get('n_controlled_collapsed'))}</td>"
            "</tr>"
        )

    # Pillar 3 table by pool & per-target-body
    p3_rows: list[str] = []
    for pname in _ACTIVE_POOL_ORDER:
        pm = _as_map(p3_by_pool.get(pname))
        if (_to_int(pm.get("n_scenarios"), 0) or 0) <= 0:
            continue
        p3_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pname)}</code></td>"
            f"<td>{_fmt(pm.get('n_scenarios'))}</td>"
            f"<td>{_fmt_num(pm.get('mean_unprojected_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_lomo_controlled_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_inductive_lomo_controlled_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_self_controlled_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_layer0_graph_lomo_acc'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('mean_rewired_null_lomo_acc'), 4)}</td>"
            "</tr>"
        )

    p3_body_data, p3_bodies, _ = _collect_p3_per_body_primary(p3_per_sc, body_families)
    p3_body_rows: list[str] = []
    for bid in p3_bodies:
        rec = p3_body_data[bid]
        unp = _to_float(rec.get("unprojected_acc"))
        lomo = _to_float(rec.get("lomo_controlled_acc"))
        delta = (lomo - unp) if (lomo is not None and unp is not None) else None
        p3_body_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{html.escape(str(rec.get('family') or 'N/A'))}</td>"
            f"<td>{html.escape(str(rec.get('donor_tag') or 'N/A'))}</td>"
            f"<td>{_fmt_num(unp, 4)}</td>"
            f"<td>{_fmt_num(lomo, 4)}</td>"
            f"<td>{_fmt_num(delta, 4, signed=True)}</td>"
            f"<td>{_fmt_num(rec.get('inductive_lomo_controlled_acc'), 4)}</td>"
            f"<td>{_fmt_num(rec.get('layer0_graph_lomo_acc'), 4)}</td>"
            f"<td>{_fmt_num(rec.get('rewired_null_lomo_acc'), 4)}</td>"
            "</tr>"
        )

    # Pillar 4 table
    p4_rows = [
        (
            "Normal (primary_state_normal)",
            _fmt(p4.get("n_primary_state_normal")),
            _fmt_num(p4_norm.get("sheaf_orthogonal_cosine"), 4),
            _fmt_num(p4_norm.get("translation_only_cosine"), 4),
            _fmt_num(p4_norm.get("raw_identity_cosine"), 4),
            _fmt_num(p4_norm.get("rewired_action_null_cosine"), 4),
            _fmt_num(p4_norm.get("delta_vs_translation_cosine"), 4, signed=True),
            _fmt_num(p4_norm.get("sheaf_orthogonal_nn_top1_acc"), 4),
        ),
        (
            "Corrupt (anomaly_state_corrupt)",
            _fmt(p4.get("n_anomaly_state_corrupt")),
            _fmt_num(p4_corr.get("sheaf_orthogonal_cosine"), 4),
            _fmt_num(p4_corr.get("translation_only_cosine"), 4),
            _fmt_num(p4_corr.get("raw_identity_cosine"), 4),
            _fmt_num(p4_corr.get("rewired_action_null_cosine"), 4),
            _fmt_num(p4_corr.get("delta_vs_translation_cosine"), 4, signed=True),
            _fmt_num(p4_corr.get("sheaf_orthogonal_nn_top1_acc"), 4),
        ),
    ]
    p4_rows_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in p4_rows
    )

    caveats = _build_dynamic_caveats(summary)
    caveats_lis = "".join(
        f"<li><strong>{html.escape(h)}:</strong> {body}</li>" for h, body in caveats
    )

    fig_specs = [
        ("01_pillar1_depth_readout_gap", "Figure 1 — Pillar 1: Depth Readout Trajectory & Cross-Pool Gap"),
        ("02_pillar2_pure_ghost_background", "Figure 2 — Pillar 2: Pure-Ghost Background Radiation Readout"),
        ("03_pillar3_lomo_spectral_projection", "Figure 3 — Pillar 3: Cross-Architecture LOMO Spectral Projection"),
        ("04_pillar4_sheaf_and_gates", "Figure 4 — Pillar 4: Sheaf Action Generalization & E17B-G1..G5 Gate Scorecard"),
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
    ana_ver = html.escape(str(summary.get("analysis_version") or "N/A"))
    mode_str = html.escape(str(summary.get("mode") or "N/A"))
    sig_short = html.escape(str(summary.get("source_manifest_config_signature") or "N/A")[:16])
    runtime_s = _fmt_num(summary.get("runtime_sec"), 2)
    overlap_str = _fmt_num(pool_sum.get("max_group_overlap_ratio"), 4)
    p4_edge_cov_str = _fmt_num(p4.get("min_train_edge_coverage"), 4)
    p4_auroc_str = _fmt_num(p4.get("normal_vs_corrupt_auroc"), 4)
    # Keep _fmt_pm imported & exercised cleanly for P-6 helper parity
    _ = _fmt_pm

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — exp17b Ghost Projection Pilot Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; line-height: 1.48; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 24px; }}
  header {{ background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; color: #f8fafc; padding: 22px 26px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .meta {{ color: #94a3b8; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #f8fafc; margin-bottom: 4px; }}
  .kpi-sub {{ font-size: 11.5px; color: #cbd5e1; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .warn-card {{ background: #2d1f14; border-color: #d97706; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #f8fafc; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
  .sub-meta {{ font-size: 12.5px; color: #94a3b8; margin-bottom: 10px; }}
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
  ul.findings {{ margin: 6px 0 0 0; padding-left: 20px; font-size: 13px; color: #fef3c7; }}
  ul.findings li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Project Ghost — exp17b Ghost Projection &amp; Readout Pilot Report</h1>
    <div class="meta">Schema: {schema_ver} | Analysis: {ana_ver} | Mode: {mode_str} | Manifest Sig: {sig_short} | Runtime: {runtime_s} s</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Pre-Registered Gate Summary (E17B-G1..G5)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Gate</th><th>Name</th><th>Status</th><th>Observed</th><th>Criterion</th></tr></thead>
      <tbody>{"".join(gate_rows) or '<tr><td colspan="5">No gate evaluation payload present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card warn-card">
    <h2>Honest Diagnostics &amp; Caveats</h2>
    <ul class="findings">{caveats_lis}</ul>
  </section>

  {"".join(fig_blocks)}

  <section class="card">
    <h2>Scenario Pool Hygiene &amp; Source Bodies</h2>
    <div class="sub-meta">Total scenarios: {_fmt(pool_sum.get('n_total_scenarios'))} | max_group_overlap_ratio: <code>{overlap_str}</code></div>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Pool</th><th>Count</th><th>Scenarios (sample)</th></tr></thead>
      <tbody>{"".join(pool_rows) or '<tr><td colspan="3">No pool_summary data present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Body ID</th><th>Family</th><th>Hidden Dim</th><th>Layers</th><th>Source Model ID</th></tr></thead>
      <tbody>{"".join(model_rows) or '<tr><td colspan="5">No body metadata present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 1 — Depth Readout Gap</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Pool</th><th>n</th><th>d0 Ridge</th><th>d{_fmt_num(ana_depth, 0)} Ridge</th><th>Native LLM</th><th>Gap vs Native</th><th>Gap vs d0</th><th>Label Null</th><th>Majority</th></tr></thead>
      <tbody>{"".join(p1_rows) or '<tr><td colspan="9">No Pillar 1 pool summary present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Body ID (Primary Pool)</th><th>Family</th><th>d0 Ridge</th><th>d{_fmt_num(ana_depth, 0)} Ridge</th><th>Native LLM</th><th>Gap vs Native</th><th>Gap vs d0</th><th>Label Null</th></tr></thead>
      <tbody>{"".join(p1_body_rows) or '<tr><td colspan="8">No Pillar 1 per-body breakdown present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 2 — Pure-Ghost Background Radiation Readout</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Pool</th><th>n</th><th>Ctrl Harmonic</th><th>Inductive Ctrl</th><th>Ctrl Eigenmap</th><th>Raw Harmonic</th><th>Single-Body Ctrl</th><th>Layer-0 Graph</th><th>Rewired Null</th><th>Collapsed</th></tr></thead>
      <tbody>{"".join(p2_rows) or '<tr><td colspan="10">No Pillar 2 pool summary present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 3 — Cross-Architecture LOMO Spectral Projection (λ={_format_float_key(lam_def)})</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Pool</th><th>n</th><th>Unprojected</th><th>LOMO Ctrl</th><th>Inductive LOMO</th><th>Self Ctrl</th><th>Layer-0 Donor</th><th>Rewired Null</th></tr></thead>
      <tbody>{"".join(p3_rows) or '<tr><td colspan="8">No Pillar 3 pool summary present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Target Body (Primary Pool)</th><th>Family</th><th>Donor Profile</th><th>Unprojected</th><th>LOMO Ctrl</th><th>Δ vs Unproj</th><th>Inductive LOMO</th><th>Layer-0 Donor</th><th>Rewired Null</th></tr></thead>
      <tbody>{"".join(p3_body_rows) or '<tr><td colspan="9">No Pillar 3 per-body breakdown present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 4 — Sheaf Action Generalization &amp; Corruption Collapse</h2>
    <div class="sub-meta">min_train_edge_coverage: <code>{p4_edge_cov_str}</code> | Normal vs Corrupt AUROC: <code>{p4_auroc_str}</code></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Pool</th><th>n</th><th>Sheaf Orthogonal</th><th>Translation Only</th><th>Raw Identity</th><th>Rewired Action Null</th><th>Δ vs Trans</th><th>Sheaf NN Top-1</th></tr></thead>
      <tbody>{p4_rows_html}</tbody>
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


def render_all_exp17b_projection_artifacts(
    summary_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Read ``summary_path`` strictly read-only and emit 4 PNGs plus ``report.html``."""
    s_path = Path(summary_path)
    if not s_path.is_file():
        raise FileNotFoundError(f"summary.json not found: {s_path}")
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError(
            f"summary.json root must be a JSON object, got {type(summary).__name__}."
        )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    image_paths: dict[str, Path] = {
        "01_pillar1_depth_readout_gap": plot_pillar1_depth_readout_gap(
            summary, target_dir / "01_pillar1_depth_readout_gap.png"
        ),
        "02_pillar2_pure_ghost_background": plot_pillar2_pure_ghost_background(
            summary, target_dir / "02_pillar2_pure_ghost_background.png"
        ),
        "03_pillar3_lomo_spectral_projection": plot_pillar3_lomo_spectral_projection(
            summary, target_dir / "03_pillar3_lomo_spectral_projection.png"
        ),
        "04_pillar4_sheaf_and_gates": plot_pillar4_sheaf_and_gates(
            summary, target_dir / "04_pillar4_sheaf_and_gates.png"
        ),
    }
    report_path = render_exp17b_projection_html_report(
        summary, image_paths, target_dir / "report.html"
    )
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp17b summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_path",
        type=Path,
        required=True,
        help="Path to existing exp17b summary.json (read-only).",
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
    """CLI entrypoint for read-only exp17b Ghost Projection visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_exp17b_projection_artifacts(args.summary_path, args.out_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_pillar1_depth_readout_gap",
    "plot_pillar2_pure_ghost_background",
    "plot_pillar3_lomo_spectral_projection",
    "plot_pillar4_sheaf_and_gates",
    "render_all_exp17b_projection_artifacts",
    "render_exp17b_projection_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
