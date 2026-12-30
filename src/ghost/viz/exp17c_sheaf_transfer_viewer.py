"""Headless visualization and standalone HTML report builder for ``exp17c_sheaf_transfer_pilot``.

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


def _fmt_pct(val: Any, digits: int = 1, none_str: str = "N/A") -> str:
    fv = _to_float(val)
    if fv is None:
        return none_str
    return _clean_text_zero(f"{_fmt_num(fv * 100.0, digits)}%")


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
            if str(k) != "E17C-G1" and _as_map(g).get("passed") is True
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
            .replace("min_train_edge_coverage_", "cov_")
            .replace("max_group_overlap_ratio", "ov")
            .replace("n_primary_state_normal", "n_prim")
            .replace("n_excluded_in_primary", "n_excl")
            .replace("all_metrics_finite", "fin")
            .replace("s2s_1step_", "s1_")
            .replace("s2s_2step_", "s2_")
            .replace("sheaf_cos", "sh")
            .replace("transfer_cos", "trf")
            .replace("unaligned_cos", "unalg")
            .replace("rewired_null_cos", "null")
            .replace("shuffled_gauge_cos", "shuf")
            .replace("layer0_donor_cos", "l0")
            .replace("layer0_sheaf_cos", "d0")
            .replace("identity_cos", "id")
            .replace("retention_vs_self", "ret")
            .replace("self_gain_vs_null", "dg_self")
            .replace("transfer_gain_vs_null", "dg_trf")
            .replace("identity_no_rollout_acc", "id")
            .replace("rewired_null_rollout_acc", "null")
            .replace("layer0_self_rollout_acc", "l0_self")
            .replace("layer0_transfer_rollout_acc", "l0_trf")
            .replace("self_rollout_acc", "self")
            .replace("transfer_rollout_acc", "trf")
            .replace("_rollout_acc", "")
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


def _sorted_depth_entries(by_depth: Mapping[str, Any]) -> list[tuple[float, Mapping[str, Any]]]:
    rows: list[tuple[float, Mapping[str, Any]]] = []
    for dk, raw in by_depth.items():
        entry = _as_map(raw)
        if not entry:
            continue
        dp = _to_float(entry.get("depth_pct"))
        if dp is None:
            dp = _to_float(dk)
        if dp is not None:
            rows.append((dp, entry))
    rows.sort(key=lambda t: t[0])
    return rows


# ---------------------------------------------------------------------------
# Figure 1: Pillar 1 — Lexical-Free s2s & u->v Depth-Trajectory Dynamics
# ---------------------------------------------------------------------------


def plot_exp17c_s2s_and_uv_dynamics(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 1 s2s 1-step/2-step comparison (left) and u->v + s2s depth trajectory (right)."""
    out = _ensure_parent(out_path)
    p1 = _as_map(summary.get("pillar1_s2s_and_uv_dynamics"))
    p1_an = _as_map(p1.get("at_analysis_depth"))
    p1_l0 = _as_map(p1.get("at_layer0"))
    by_depth = _as_map(p1.get("by_depth"))
    cfg = _as_map(summary.get("config"))
    ana_depth = _to_float(p1.get("analysis_depth_pct"), _to_float(cfg.get("analysis_depth_pct"), 75.0)) or 75.0
    l0_depth = _to_float(p1.get("layer0_depth_pct"), _to_float(cfg.get("layer0_depth_pct"), 0.0)) or 0.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 6.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.20, left=0.06, right=0.98)

    # ---- Left panel (A): s2s 1-step & non-returning 2-step rollout cosine ----
    s1_an = _as_map(p1_an.get("s2s_1step"))
    s2_an = _as_map(p1_an.get("s2s_2step_non_returning"))
    s1_l0 = _as_map(p1_l0.get("s2s_1step"))
    s2_l0 = _as_map(p1_l0.get("s2s_2step_non_returning"))

    cond_specs = [
        ("Sheaf Q_a", s1_an.get("sheaf_orthogonal"), s2_an.get("sheaf_orthogonal")),
        ("Translation", s1_an.get("translation_only"), s2_an.get("translation_only")),
        ("Identity", s1_an.get("identity"), s2_an.get("identity")),
        ("Rewired Null", s1_an.get("rewired_action_null"), s2_an.get("rewired_action_null")),
        (
            f"Layer-{_fmt_num(l0_depth, 0)} Sheaf",
            s1_l0.get("sheaf_orthogonal"),
            s2_l0.get("sheaf_orthogonal"),
        ),
    ]
    v1_list = [_nested_float(c[1], "mean_cosine_sim") for c in cond_specs]
    v2_list = [_nested_float(c[2], "mean_cosine_sim") for c in cond_specs]
    has_left = any(v is not None for v in v1_list + v2_list)

    if not has_left:
        _draw_placeholder(
            ax_l,
            f"(A) Lexical-Free s2s Rollout at Depth {_fmt_num(ana_depth, 0)}%",
            "No Pillar 1 s2s rollout metrics available in summary.json",
        )
    else:
        xc = np.arange(len(cond_specs), dtype=np.float64)
        bw = 0.35
        h1 = [v if v is not None else 0.0 for v in v1_list]
        h2 = [v if v is not None else 0.0 for v in v2_list]

        bars1 = ax_l.bar(
            xc - bw / 2.0,
            h1,
            width=bw,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.6,
            label="s2s 1-Step Rollout",
            zorder=3,
        )
        bars2 = ax_l.bar(
            xc + bw / 2.0,
            h2,
            width=bw,
            color=_OI_ORANGE,
            edgecolor="#0f172a",
            linewidth=0.6,
            label="s2s 2-Step (Non-Returning)",
            zorder=3,
        )

        all_vals = [v for v in v1_list + v2_list if v is not None]
        y_lo = min(0.0, min(all_vals))
        y_hi = max(0.35, max(all_vals))
        y_span = max(y_hi - y_lo, 0.3)

        for bars, raw_vs in ((bars1, v1_list), (bars2, v2_list)):
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                is_neg = rv < 0.0
                offset = -0.022 * y_span if is_neg else 0.018 * y_span
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rv + offset,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="top" if is_neg else "bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=_OI_DARK,
                    zorder=6,
                )

        ax_l.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)

        # NN Top-1 callout box
        nn1_sheaf = _nested_float(s1_an, "sheaf_orthogonal", "nn_top1_acc")
        nn2_sheaf = _nested_float(s2_an, "sheaf_orthogonal", "nn_top1_acc")
        nn1_id = _nested_float(s1_an, "identity", "nn_top1_acc")
        nn1_null = _nested_float(s1_an, "rewired_action_null", "nn_top1_acc")
        nn1_l0 = _nested_float(s1_l0, "sheaf_orthogonal", "nn_top1_acc")
        ann_lines = [
            f"NN Top-1 Acc (d{_fmt_num(ana_depth, 0)}%):",
            f"  Sheaf 1s / 2s(NR): {_fmt_num(nn1_sheaf, 3)} / {_fmt_num(nn2_sheaf, 3)}",
            f"  Id / Null / d{_fmt_num(l0_depth, 0)} (1s): {_fmt_num(nn1_id, 3)} / {_fmt_num(nn1_null, 3)} / {_fmt_num(nn1_l0, 3)}",
        ]
        ax_l.text(
            0.98,
            0.97,
            _clean_text_zero("\n".join(ann_lines)),
            transform=ax_l.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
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

        ax_l.set_ylim(y_lo - (0.14 * y_span if y_lo < 0.0 else 0.04), y_hi + 0.34 * y_span)
        ax_l.set_xticks(xc)
        ax_l.set_xticklabels([c[0] for c in cond_specs], fontsize=8.5, fontweight="bold")
        ax_l.set_ylabel("Held-Out Mean Cosine Similarity", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title(
            f"(A) Lexical-Free s2s Rollout Cosine at Depth {_fmt_num(ana_depth, 0)}%",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=8.2,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Depth trajectory of u->v Normal/Corrupt + s2s ----
    depth_rows = _sorted_depth_entries(by_depth)
    if not depth_rows:
        _draw_placeholder(
            ax_r,
            "(B) Depth Trajectory: u -> v Normal vs Corrupt & s2s",
            "No Pillar 1 depth trajectory data available in summary.json",
        )
    else:
        xs = [r[0] for r in depth_rows]
        curves = [
            (
                "u -> v Normal Sheaf",
                [_nested_float(r[1], "uv_normal", "sheaf_orthogonal", "mean_cosine_sim") for r in depth_rows],
                _OI_BLUE,
                "-",
                "o",
                2.4,
            ),
            (
                "u -> v Corrupt Sheaf",
                [_nested_float(r[1], "uv_corrupt", "sheaf_orthogonal", "mean_cosine_sim") for r in depth_rows],
                _OI_VERMILION,
                "--",
                "^",
                2.2,
            ),
            (
                "s2s 1-Step Sheaf",
                [_nested_float(r[1], "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim") for r in depth_rows],
                _OI_GREEN,
                "-",
                "s",
                2.2,
            ),
            (
                "s2s 2-Step (NR) Sheaf",
                [_nested_float(r[1], "s2s_2step_non_returning", "sheaf_orthogonal", "mean_cosine_sim") for r in depth_rows],
                _OI_PURPLE,
                "-.",
                "D",
                1.9,
            ),
        ]
        all_y: list[float] = []
        for lbl, ys_raw, col, ls, mrk, lw in curves:
            pts = [(x, y) for x, y in zip(xs, ys_raw) if y is not None]
            if not pts:
                continue
            px = [p[0] for p in pts]
            py = [p[1] for p in pts]
            all_y.extend(py)
            ax_r.plot(
                px,
                py,
                color=col,
                linestyle=ls,
                marker=mrk,
                linewidth=lw,
                markersize=6.2,
                label=lbl,
                zorder=4,
            )

        ax_r.axhline(0.0, color=_OI_SLATE, linewidth=0.8, alpha=0.7, zorder=1)
        ax_r.axvline(ana_depth, color=_OI_BLUE, linestyle=":", linewidth=1.3, alpha=0.75, zorder=2)

        auroc_cos = _to_float(p1_an.get("uv_normal_vs_corrupt_auroc"))
        auroc_delta = _to_float(p1_an.get("uv_normal_vs_corrupt_delta_auroc"))
        cov_s2s = _to_float(p1.get("min_train_edge_coverage_s2s"))
        cov_uv = _to_float(p1.get("min_train_edge_coverage_uv"))
        info_lines = [
            f"At d{_fmt_num(ana_depth, 0)}%:",
            f"  u -> v AUROC (cos): {_fmt_num(auroc_cos, 4)}",
            f"  u -> v AUROC (Δ trans): {_fmt_num(auroc_delta, 4)}",
            f"  Min edge cov (s2s/uv): {_fmt_num(cov_s2s, 2)} / {_fmt_num(cov_uv, 2)}",
        ]
        ax_r.text(
            0.02,
            0.97,
            _clean_text_zero("\n".join(info_lines)),
            transform=ax_r.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color=_OI_DARK,
            bbox={
                "boxstyle": "round,pad=0.38",
                "facecolor": "#f8fafc",
                "edgecolor": _OI_SLATE,
                "linewidth": 0.9,
                "alpha": 0.95,
            },
            zorder=7,
        )

        y_lo = min(0.0, min(all_y)) if all_y else -0.1
        y_hi = max(0.4, max(all_y)) if all_y else 1.0
        y_sp = max(y_hi - y_lo, 0.3)
        ax_r.set_ylim(y_lo - 0.10 * y_sp, y_hi + 0.32 * y_sp)
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels([f"{_fmt_num(v, 0)}%" for v in xs], fontsize=8.6)
        ax_r.set_xlabel("Normalized Network Depth (%)", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_ylabel("Held-Out Mean Cosine Similarity", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title(
            "(B) Depth Trajectory: u -> v Normal vs Corrupt & s2s",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17c Pillar 1 — Lexical-Free s2s Rollout & u -> v Depth Dynamics  |  Verdict: {gate_str}"
        ),
        fontsize=12.3,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Pillar 2 — Cross-Architecture Zero-Shot Gauge Conjugation Transfer
# ---------------------------------------------------------------------------


def plot_exp17c_cross_arch_sheaf_transfer(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 2 gate pair-set transfer vs controls (left) and directed per-pair breakdown (right)."""
    out = _ensure_parent(out_path)
    p2 = _as_map(summary.get("pillar2_cross_arch_transfer"))
    pair_set = str(p2.get("pair_set_for_gates") or "all_pairs")
    by_ptype = _as_map(p2.get("by_pair_type"))
    gate_blk = _as_map(by_ptype.get(pair_set))
    if not gate_blk:
        gate_blk = _as_map(by_ptype.get("all_pairs"))
    per_pair = _as_map(p2.get("per_pair"))
    ana_depth = _to_float(p2.get("analysis_depth_pct"), 75.0) or 75.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.4, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.34, top=0.84, bottom=0.22, left=0.06, right=0.98)

    # ---- Left panel (A): Transfer vs all 5 controls across uv, s2s 1-step, s2s 2-step ----
    track_defs = [
        ("u -> v\nTransition", _as_map(gate_blk.get("uv"))),
        ("s2s 1-Step\nRollout", _as_map(gate_blk.get("s2s_1step"))),
        ("s2s 2-Step\n(Non-Returning)", _as_map(gate_blk.get("s2s_2step_non_returning"))),
    ]
    cond_defs = [
        ("Target Self", "target_self_sheaf", _OI_DARK),
        ("Transfer Q_hat", "transfer_sheaf", _OI_BLUE),
        ("Unaligned Donor", "unaligned_donor", _OI_ORANGE),
        ("Rewired Null", "rewired_action_null", _OI_VERMILION),
        ("Shuffled Gauge", "shuffled_gauge_null", _OI_PURPLE),
        ("Layer-0 Donor", "layer0_donor_transfer", _OI_SLATE),
    ]

    all_vals_l: list[float] = []
    for _, tmap in track_defs:
        for _, ckey, _ in cond_defs:
            fv = _nested_float(tmap, ckey, "mean_cosine_sim")
            if fv is not None:
                all_vals_l.append(fv)

    if not all_vals_l:
        _draw_placeholder(
            ax_l,
            f"(A) Zero-Shot Sheaf Transfer ({pair_set})",
            "No Pillar 2 transfer metrics available in summary.json",
        )
    else:
        xg = np.arange(len(track_defs), dtype=np.float64)
        n_conds = len(cond_defs)
        bw = 0.13
        y_lo = min(0.0, min(all_vals_l))
        y_hi = max(0.35, max(all_vals_l))
        y_span = max(y_hi - y_lo, 0.35)

        for c_idx, (clbl, ckey, col) in enumerate(cond_defs):
            off = (c_idx - (n_conds - 1) / 2.0) * bw
            raw_vs = [_nested_float(tmap, ckey, "mean_cosine_sim") for _, tmap in track_defs]
            hs = [v if v is not None else 0.0 for v in raw_vs]
            bars = ax_l.bar(
                xg + off,
                hs,
                width=bw,
                color=col,
                edgecolor="#0f172a",
                linewidth=0.5,
                label=clbl,
                zorder=3,
            )
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                is_neg = rv < 0.0
                pad = -0.020 * y_span if is_neg else 0.018 * y_span
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rv + pad,
                    _fmt_num(rv, 2),
                    ha="center",
                    va="top" if is_neg else "bottom",
                    fontsize=6.4,
                    fontweight="bold" if ckey in ("target_self_sheaf", "transfer_sheaf") else "normal",
                    color=_OI_DARK,
                    rotation=90,
                    zorder=6,
                )

        ax_l.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)

        ret_uv = _to_float(gate_blk.get("uv_retention_vs_self"))
        ret_s1 = _to_float(gate_blk.get("s2s_1step_retention_vs_self"))
        ret_s2 = _to_float(gate_blk.get("s2s_2step_retention_vs_self"))
        n_pairs = _to_int(gate_blk.get("n_pairs"), 0)
        ret_lines = [
            f"Retention vs Target Self ({pair_set}, n={n_pairs}):",
            f"  u -> v: {_fmt_pct(ret_uv)}   |   s2s 1s: {_fmt_pct(ret_s1)}   |   s2s 2s(NR): {_fmt_pct(ret_s2)}",
        ]
        ax_l.text(
            0.50,
            0.97,
            _clean_text_zero("\n".join(ret_lines)),
            transform=ax_l.transAxes,
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=_OI_DARK,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#f0f9ff",
                "edgecolor": _OI_BLUE,
                "linewidth": 0.9,
                "alpha": 0.95,
            },
            zorder=7,
        )

        ax_l.set_ylim(y_lo - (0.18 * y_span if y_lo < 0.0 else 0.04), y_hi + 0.34 * y_span)
        ax_l.set_xticks(xg)
        ax_l.set_xticklabels([t[0] for t in track_defs], fontsize=8.8, fontweight="bold")
        ax_l.set_ylabel("Held-Out Mean Cosine Similarity", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title(
            f"(A) Zero-Shot Gauge Conjugation Transfer ({pair_set}, d{_fmt_num(ana_depth, 0)}%)",
            fontsize=10.3,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            fontsize=7.6,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Directed donor -> target pair breakdown ----
    pair_rows: list[tuple[str, Mapping[str, Any]]] = []
    for pkey, raw in per_pair.items():
        pm = _as_map(raw)
        if pm:
            pair_rows.append((str(pkey), pm))
    # Sort cross_family first, then direction_tag, then pair key
    pair_rows.sort(
        key=lambda t: (
            0 if str(t[1].get("pair_type")) == "cross_family" else 1,
            str(t[1].get("direction_tag") or ""),
            t[0],
        )
    )

    if not pair_rows:
        _draw_placeholder(
            ax_r,
            "(B) Directed Donor -> Target Pair Transfer",
            "No per_pair transfer entries available in summary.json",
        )
    else:
        # Display top-to-bottom in sorted order
        pair_rows_rev = list(reversed(pair_rows))
        yp = np.arange(len(pair_rows_rev), dtype=np.float64)
        bh = 0.25

        uv_vs = [_nested_float(r[1], "uv", "transfer_sheaf", "mean_cosine_sim") for r in pair_rows_rev]
        s1_vs = [_nested_float(r[1], "s2s_1step", "transfer_sheaf", "mean_cosine_sim") for r in pair_rows_rev]
        ga_vs = [_to_float(r[1].get("gauge_align_test_cos")) for r in pair_rows_rev]

        all_x = [v for v in uv_vs + s1_vs + ga_vs if v is not None]
        x_lo = min(0.0, min(all_x, default=0.0))
        x_hi = max(0.35, max(all_x, default=1.0))
        x_sp = max(x_hi - x_lo, 0.35)

        b_uv = ax_r.barh(
            yp + bh,
            [v if v is not None else 0.0 for v in uv_vs],
            height=bh,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.5,
            label="u -> v Transfer Cos",
            zorder=3,
        )
        b_s1 = ax_r.barh(
            yp,
            [v if v is not None else 0.0 for v in s1_vs],
            height=bh,
            color=_OI_GREEN,
            edgecolor="#0f172a",
            linewidth=0.5,
            label="s2s 1-Step Transfer Cos",
            zorder=3,
        )
        b_ga = ax_r.barh(
            yp - bh,
            [v if v is not None else 0.0 for v in ga_vs],
            height=bh,
            color=_OI_SKY,
            edgecolor="#0f172a",
            linewidth=0.5,
            label="Static Gauge Align (Test)",
            zorder=3,
        )

        for bars, raw_vs in ((b_uv, uv_vs), (b_s1, s1_vs), (b_ga, ga_vs)):
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                is_neg = rv < 0.0
                pad = -0.015 * x_sp if is_neg else 0.015 * x_sp
                ax_r.text(
                    rv + pad,
                    bar.get_y() + bar.get_height() / 2.0,
                    _fmt_num(rv, 3),
                    ha="right" if is_neg else "left",
                    va="center",
                    fontsize=6.5,
                    color=_OI_DARK,
                    zorder=6,
                )

        ax_r.axvline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)

        tick_lbls: list[str] = []
        tick_cols: list[str] = []
        dir_palette: dict[str, str] = {}
        for pkey, pm in pair_rows_rev:
            donor = _short_label(str(pm.get("donor_body") or pkey.split("->")[0]), 14)
            target = _short_label(
                str(pm.get("target_body") or (pkey.split("->")[1] if "->" in pkey else "")), 14
            )
            dtag = str(pm.get("direction_tag") or pm.get("pair_type") or "")
            ptype = str(pm.get("pair_type") or "")
            if dtag not in dir_palette:
                if ptype == "same_family":
                    dir_palette[dtag] = _OI_SLATE
                else:
                    dir_palette[dtag] = _SERIES_COLORS[len(dir_palette) % len(_SERIES_COLORS)]
            tick_lbls.append(f"{donor} -> {target}\n[{dtag}]")
            tick_cols.append(dir_palette[dtag])

        ax_r.set_yticks(yp)
        ax_r.set_yticklabels(tick_lbls, fontsize=7.5)
        for t_lbl, t_col in zip(ax_r.get_yticklabels(), tick_cols):
            t_lbl.set_color(t_col)
            t_lbl.set_fontweight("bold")

        ax_r.set_xlim(x_lo - (0.14 * x_sp if x_lo < 0.0 else 0.02), x_hi + 0.22 * x_sp)
        ax_r.set_xlabel("Held-Out Mean Cosine Similarity", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title(
            f"(B) Directed Pair Transfer & Static Gauge Alignment (d{_fmt_num(ana_depth, 0)}%)",
            fontsize=10.3,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            fontsize=7.6,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17c Pillar 2 — Zero-Shot Cross-Architecture Sheaf Transfer  |  Verdict: {gate_str}"
        ),
        fontsize=12.3,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Pillar 3 — End-to-End Latent Sheaf Rollout Task Decoding
# ---------------------------------------------------------------------------


def plot_exp17c_sheaf_rollout_decoding(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Pillar 3 1-step & 2-step rollout decoding (left) and per-body / algebra breakdown (right)."""
    out = _ensure_parent(out_path)
    p3 = _as_map(summary.get("pillar3_rollout_decoding"))
    p3_an = _as_map(p3.get("at_analysis_depth"))
    s1 = _as_map(p3_an.get("s2s_1step"))
    s2 = _as_map(p3_an.get("s2s_2step_non_returning"))
    per_body = _as_map(p3.get("per_target_body"))
    by_alg = _as_map(p3.get("by_algebra_class"))
    body_families = _as_map(summary.get("body_families"))
    ana_depth = _to_float(p3.get("analysis_depth_pct"), 75.0) or 75.0
    l0_depth = _to_float(p3.get("layer0_depth_pct"), 0.0) or 0.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.2, 6.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.22, left=0.06, right=0.98)

    # ---- Left panel (A): Overall 1-step & 2-step rollout task decoding ----
    method_defs = [
        ("Self\nSheaf", "self_sheaf_rollout_acc"),
        ("Cross-Arch\nTransfer", "cross_arch_transfer_rollout_acc"),
        ("Identity\n(No Rollout)", "identity_no_rollout_acc"),
        ("Rewired\nNull", "rewired_action_null_rollout_acc"),
        (f"Layer-{_fmt_num(l0_depth, 0)}\nSelf", "layer0_self_rollout_acc"),
        (f"Layer-{_fmt_num(l0_depth, 0)}\nTransfer", "layer0_transfer_rollout_acc"),
        ("Native\nLLM", "native_llm_acc"),
    ]
    v1_l = [_to_float(s1.get(k)) for _, k in method_defs]
    v2_l = [_to_float(s2.get(k)) for _, k in method_defs]
    ub1 = _to_float(s1.get("oracle_direct_stalk_ridge_acc"))
    ub2 = _to_float(s2.get("oracle_direct_stalk_ridge_acc"))
    has_left = any(v is not None for v in v1_l + v2_l)

    if not has_left:
        _draw_placeholder(
            ax_l,
            f"(A) Latent Rollout Task Decoding (d{_fmt_num(ana_depth, 0)}%)",
            "No Pillar 3 rollout decoding metrics available in summary.json",
        )
    else:
        xm = np.arange(len(method_defs), dtype=np.float64)
        bw = 0.36
        b1 = ax_l.bar(
            xm - bw / 2.0,
            [v if v is not None else 0.0 for v in v1_l],
            width=bw,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.55,
            label="1-Step s2s Rollout",
            zorder=3,
        )
        b2 = ax_l.bar(
            xm + bw / 2.0,
            [v if v is not None else 0.0 for v in v2_l],
            width=bw,
            color=_OI_GREEN,
            edgecolor="#0f172a",
            linewidth=0.55,
            label="2-Step (NR) s2s Rollout",
            zorder=3,
        )

        all_y = [v for v in v1_l + v2_l + [ub1, ub2] if v is not None]
        y_hi = max(0.45, max(all_y))

        for bars, raw_vs in ((b1, v1_l), (b2, v2_l)):
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(rv, 0.0) + 0.015,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color=_OI_DARK,
                    rotation=90,
                    zorder=6,
                )

        if ub1 is not None:
            ax_l.axhline(
                ub1,
                color=_OI_VERMILION,
                linestyle="--",
                linewidth=1.5,
                label=f"In-Fold Stalk Upper Bound 1s ({_fmt_num(ub1, 3)})",
                zorder=4,
            )
            ax_l.scatter(
                [0.0],
                [ub1],
                marker="D",
                s=55,
                color=_OI_VERMILION,
                edgecolor="white",
                linewidth=0.8,
                zorder=7,
            )
        if ub2 is not None and (ub1 is None or abs(ub2 - ub1) > 0.004):
            ax_l.axhline(
                ub2,
                color=_OI_PURPLE,
                linestyle=":",
                linewidth=1.5,
                label=f"In-Fold Stalk Upper Bound 2s ({_fmt_num(ub2, 3)})",
                zorder=4,
            )

        ax_l.set_ylim(0.0, min(1.22, y_hi + 0.24))
        ax_l.set_xticks(xm)
        ax_l.set_xticklabels([m[0] for m in method_defs], fontsize=7.8, fontweight="bold")
        ax_l.set_ylabel("Task Answer Decoding Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_l.set_title(
            f"(A) Latent Rollout Decoding vs Controls (d{_fmt_num(ana_depth, 0)}%)",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            fontsize=7.6,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Per-target-body & algebra-class 1-step rollout decoding ----
    cats: list[tuple[str, Mapping[str, Any]]] = []
    sorted_bodies = sorted(str(b) for b in per_body.keys())
    for bid in sorted_bodies:
        bm = _as_map(_as_map(per_body[bid]).get("s2s_1step"))
        if bm:
            fam = str(body_families.get(bid) or "")
            lbl = f"{_short_label(bid, 14)}\n({fam})" if fam else _short_label(bid, 16)
            cats.append((lbl, bm))
    n_body_cats = len(cats)
    for cls_key, cls_lbl in (("commutative", "Commutative\n(Algebra)"), ("noncommutative", "Non-Comm.\n(Algebra)")):
        am = _as_map(_as_map(by_alg.get(cls_key)).get("s2s_1step"))
        if am and any(_to_float(am.get(k)) is not None for k in ("self_sheaf_rollout_acc", "cross_arch_transfer_rollout_acc")):
            cats.append((cls_lbl, am))

    if not cats:
        _draw_placeholder(
            ax_r,
            f"(B) Per-Body & Algebra 1-Step Decoding (d{_fmt_num(ana_depth, 0)}%)",
            "No per-target-body or algebra-class Pillar 3 metrics available",
        )
    else:
        xc = np.arange(len(cats), dtype=np.float64)
        bar_specs = [
            ("Self Sheaf", "self_sheaf_rollout_acc", _OI_BLUE),
            ("Cross-Arch Transfer", "cross_arch_transfer_rollout_acc", _OI_SKY),
            ("Rewired Null", "rewired_action_null_rollout_acc", _OI_VERMILION),
            ("Native LLM", "native_llm_acc", _OI_ORANGE),
        ]
        bw = 0.19
        max_h = 0.35
        for s_idx, (slbl, skey, scol) in enumerate(bar_specs):
            off = (s_idx - 1.5) * bw
            raw_vs = [_to_float(c[1].get(skey)) for c in cats]
            hs = [v if v is not None else 0.0 for v in raw_vs]
            max_h = max(max_h, max(hs, default=0.0))
            bars = ax_r.bar(
                xc + off,
                hs,
                width=bw,
                color=scol,
                edgecolor="#0f172a",
                linewidth=0.5,
                label=slbl,
                zorder=3,
            )
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(rv, 0.0) + 0.015,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    fontweight="bold" if s_idx in (0, 1) else "normal",
                    color=_OI_DARK,
                    rotation=90,
                    zorder=6,
                )

        if 0 < n_body_cats < len(cats):
            ax_r.axvline(
                n_body_cats - 0.5,
                color=_OI_SLATE,
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                zorder=2,
            )

        ax_r.set_ylim(0.0, min(1.22, max_h + 0.24))
        ax_r.set_xticks(xc)
        ax_r.set_xticklabels([c[0] for c in cats], fontsize=7.9, fontweight="bold")
        ax_r.set_ylabel("1-Step Rollout Decoding Accuracy", fontsize=9.8, fontweight="bold", labelpad=6)
        ax_r.set_title(
            f"(B) Per-Body & Algebra 1-Step Decoding Breakdown (d{_fmt_num(ana_depth, 0)}%)",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            fontsize=7.8,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17c Pillar 3 — End-to-End Task Answer Decoding via Pure Latent Sheaf Rollout  |  Verdict: {gate_str}"
        ),
        fontsize=12.1,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Algebraic Stratification & Pre-Registered E17C-G1..G5 Gate Scorecard
# ---------------------------------------------------------------------------


def plot_exp17c_depth_algebra_and_gates(
    summary: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Commutative vs Non-Commutative stratification (left) and E17C-G1..G5 scorecard (right)."""
    out = _ensure_parent(out_path)
    p1_alg = _as_map(_as_map(summary.get("pillar1_s2s_and_uv_dynamics")).get("by_algebra_class"))
    p2_alg = _as_map(_as_map(summary.get("pillar2_cross_arch_transfer")).get("by_algebra_class"))
    p3_alg = _as_map(_as_map(summary.get("pillar3_rollout_decoding")).get("by_algebra_class"))
    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.4, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.22, top=0.84, bottom=0.20, left=0.06, right=0.98)

    # ---- Left panel (A): Commutative vs Non-Commutative stratification ----
    def _alg_vals(cls_key: str) -> list[float | None]:
        c1 = _as_map(p1_alg.get(cls_key))
        c2 = _as_map(p2_alg.get(cls_key))
        c3 = _as_map(p3_alg.get(cls_key))
        return [
            _nested_float(c1, "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim"),
            _nested_float(c1, "s2s_2step_non_returning", "sheaf_orthogonal", "mean_cosine_sim"),
            _to_float(c1.get("s2s_commutator_fro_mean")),
            _nested_float(c2, "uv", "transfer_sheaf", "mean_cosine_sim"),
            _nested_float(c2, "s2s_1step", "transfer_sheaf", "mean_cosine_sim"),
            _nested_float(c3, "s2s_1step", "self_sheaf_rollout_acc"),
        ]

    metric_labels = [
        "s2s 1-Step\nSheaf Cos",
        "s2s 2-Step(NR)\nSheaf Cos",
        "s2s Comm.\n||[Q_a,Q_b]||_F",
        "Transfer\nu -> v Cos",
        "Transfer\ns2s 1s Cos",
        "1-Step Self\nDecode Acc",
    ]
    comm_vs = _alg_vals("commutative")
    noncomm_vs = _alg_vals("noncommutative")
    all_v = [v for v in comm_vs + noncomm_vs if v is not None]

    if not all_v:
        _draw_placeholder(
            ax_l,
            "(A) Algebraic Stratification: Commutative vs Non-Commutative",
            "No by_algebra_class metrics available in summary.json",
        )
    else:
        xm = np.arange(len(metric_labels), dtype=np.float64)
        bw = 0.35
        n_comm = _to_int(_as_map(p1_alg.get("commutative")).get("n_scenarios"))
        n_nonc = _to_int(_as_map(p1_alg.get("noncommutative")).get("n_scenarios"))
        lbl_c = f"Commutative (n={n_comm})" if n_comm is not None else "Commutative"
        lbl_nc = f"Non-Commutative (n={n_nonc})" if n_nonc is not None else "Non-Commutative"

        bc = ax_l.bar(
            xm - bw / 2.0,
            [v if v is not None else 0.0 for v in comm_vs],
            width=bw,
            color=_OI_BLUE,
            edgecolor="#0f172a",
            linewidth=0.55,
            label=lbl_c,
            zorder=3,
        )
        bnc = ax_l.bar(
            xm + bw / 2.0,
            [v if v is not None else 0.0 for v in noncomm_vs],
            width=bw,
            color=_OI_VERMILION,
            edgecolor="#0f172a",
            linewidth=0.55,
            label=lbl_nc,
            zorder=3,
        )

        y_lo = min(0.0, min(all_v))
        y_hi = max(0.35, max(all_v))
        y_sp = max(y_hi - y_lo, 0.35)

        for bars, raw_vs in ((bc, comm_vs), (bnc, noncomm_vs)):
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                is_neg = rv < 0.0
                pad = -0.022 * y_sp if is_neg else 0.018 * y_sp
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rv + pad,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="top" if is_neg else "bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color=_OI_DARK,
                    rotation=90,
                    zorder=6,
                )

        ax_l.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_l.set_ylim(y_lo - (0.16 * y_sp if y_lo < 0.0 else 0.04), y_hi + 0.30 * y_sp)
        ax_l.set_xticks(xm)
        ax_l.set_xticklabels(metric_labels, fontsize=7.8, fontweight="bold")
        ax_l.set_ylabel("Metric Value (Cosine / Norm / Accuracy)", fontsize=9.5, fontweight="bold", labelpad=6)
        ax_l.set_title(
            "(A) Algebraic Stratification: Commutative vs Non-Commutative",
            fontsize=10.4,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )
        ax_l.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            fontsize=8.2,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Visual Pre-Registered E17C-G1..G5 Gate Scorecard ----
    ax_r.set_xlim(0.0, 1.0)
    ax_r.set_ylim(0.0, 1.0)
    ax_r.axis("off")

    if not gates_map:
        _draw_placeholder(
            ax_r,
            "(B) Pre-Registered Gate Scorecard (E17C-G1..G5)",
            "No gates evaluation payload found in summary.json",
        )
    else:
        ax_r.set_title(
            "(B) Pre-Registered Gate Scorecard (E17C-G1..G5)",
            fontsize=10.4,
            fontweight="bold",
            pad=10,
            color=_OI_DARK,
        )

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
            fontsize=9.1,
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
                (0.024, y_bot + row_h * 0.26),
                0.092,
                row_h * 0.48,
                boxstyle="round,pad=0.004,rounding_size=0.010",
                facecolor=b_bg,
                edgecolor="none",
            )
            ax_r.add_patch(badge)
            ax_r.text(
                0.070,
                y_bot + row_h * 0.50,
                b_txt,
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="white",
            )

            ax_r.text(
                0.136,
                y_bot + row_h * 0.77,
                str(gk),
                ha="left",
                va="center",
                fontsize=8.1,
                fontweight="bold",
                color=_OI_DARK,
            )
            gname = _short_label(str(ge.get("name") or ""), 48)
            ax_r.text(
                0.268,
                y_bot + row_h * 0.77,
                gname,
                ha="left",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color="#334155",
            )

            obs_str = _clean_text_zero(_extract_observed_short(ge))
            crit_str = _short_label(str(ge.get("criterion") or ""), 94)
            if len(obs_str) > 88:
                split_at = obs_str.rfind(", ", 0, 88)
                if split_at == -1:
                    split_at = 88
                line2 = _short_label(obs_str[split_at:].lstrip(", "), 88)
                obs_disp = f"{obs_str[:split_at]}\n{line2}"
                ax_r.text(
                    0.136,
                    y_bot + row_h * 0.43,
                    obs_disp,
                    ha="left",
                    va="center",
                    fontsize=5.3,
                    color="#1e293b",
                    family="monospace",
                )
                ax_r.text(
                    0.136,
                    y_bot + row_h * 0.12,
                    f"Rule: {crit_str}",
                    ha="left",
                    va="center",
                    fontsize=5.3,
                    color="#64748b",
                )
            else:
                ax_r.text(
                    0.136,
                    y_bot + row_h * 0.47,
                    obs_str,
                    ha="left",
                    va="center",
                    fontsize=5.8,
                    color="#1e293b",
                    family="monospace",
                )
                ax_r.text(
                    0.136,
                    y_bot + row_h * 0.18,
                    f"Rule: {crit_str}",
                    ha="left",
                    va="center",
                    fontsize=5.6,
                    color="#64748b",
                )

    fig.suptitle(
        _clean_text_zero(
            f"exp17c Algebraic Stratification & Pre-Registered Gate Evaluation  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=12.3,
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

    # Mandatory honest caveat explaining oracle_direct_stalk_ridge_acc vs strictly unseen u0 rollout.
    p3_an = _as_map(_as_map(summary.get("pillar3_rollout_decoding")).get("at_analysis_depth"))
    ub1 = _nested_float(p3_an, "s2s_1step", "oracle_direct_stalk_ridge_acc")
    self1 = _nested_float(p3_an, "s2s_1step", "self_sheaf_rollout_acc")
    trf1 = _nested_float(p3_an, "s2s_1step", "cross_arch_transfer_rollout_acc")
    caveats.append(
        (
            "In-Fold Stalk Upper Bound vs Unseen Rollout Decoding",
            "In Pillar 3, <code>oracle_direct_stalk_ridge_acc</code> "
            f"(1-step={_fmt_num(ub1, 4)}) is an <strong>in-fold stalk upper bound</strong> "
            "evaluated directly on destination stalk vectors <code>z_b[u1]</code>/<code>z_b[u2]</code> "
            "(which may overlap training base states for some destinations), whereas all rollout methods "
            f"(<code>self_sheaf</code>={_fmt_num(self1, 4)}, <code>cross_arch_transfer</code>={_fmt_num(trf1, 4)}, "
            "<code>identity</code>, <code>rewired_null</code>) start strictly from held-out starting states "
            "<code>u0 &isin; test</code> and never inspect destination activations.",
        )
    )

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

    # Dynamic commutative vs non-commutative diagnostic
    p1_alg = _as_map(_as_map(summary.get("pillar1_s2s_and_uv_dynamics")).get("by_algebra_class"))
    c_s1 = _nested_float(p1_alg, "commutative", "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim")
    nc_s1 = _nested_float(p1_alg, "noncommutative", "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim")
    c_comm = _nested_float(p1_alg, "commutative", "s2s_commutator_fro_mean")
    nc_comm = _nested_float(p1_alg, "noncommutative", "s2s_commutator_fro_mean")
    if c_s1 is not None or nc_s1 is not None:
        caveats.append(
            (
                "Algebraic Stratification (Commutative vs Non-Commutative)",
                f"s2s 1-step Sheaf cosine: commutative={_fmt_num(c_s1, 4)} vs "
                f"non-commutative={_fmt_num(nc_s1, 4)}; "
                f"s2s commutator ||[Q_a, Q_b]||_F: commutative={_fmt_num(c_comm, 4)} vs "
                f"non-commutative={_fmt_num(nc_comm, 4)}.",
            )
        )

    p1 = _as_map(summary.get("pillar1_s2s_and_uv_dynamics"))
    cov_s2s = _to_float(p1.get("min_train_edge_coverage_s2s"))
    cov_uv = _to_float(p1.get("min_train_edge_coverage_uv"))
    if (cov_s2s is not None and cov_s2s < 1.0) or (cov_uv is not None and cov_uv < 1.0):
        caveats.append(
            (
                "Incomplete Train Edge Coverage",
                f"min_train_edge_coverage_s2s={_fmt_num(cov_s2s, 4)}, "
                f"min_train_edge_coverage_uv={_fmt_num(cov_uv, 4)} (< 1.0).",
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

    return caveats


def render_exp17c_sheaf_transfer_html_report(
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
    s2s_audit = _as_map(summary.get("s2s_graph_audit"))

    p1 = _as_map(summary.get("pillar1_s2s_and_uv_dynamics"))
    p1_an = _as_map(p1.get("at_analysis_depth"))
    p1_l0 = _as_map(p1.get("at_layer0"))
    p1_by_depth = _as_map(p1.get("by_depth"))
    p1_alg = _as_map(p1.get("by_algebra_class"))

    p2 = _as_map(summary.get("pillar2_cross_arch_transfer"))
    pair_set = str(p2.get("pair_set_for_gates") or "all_pairs")
    p2_by_pt = _as_map(p2.get("by_pair_type"))
    p2_gate_blk = _as_map(p2_by_pt.get(pair_set))
    p2_per_pair = _as_map(p2.get("per_pair"))

    p3 = _as_map(summary.get("pillar3_rollout_decoding"))
    p3_an = _as_map(p3.get("at_analysis_depth"))
    p3_per_body = _as_map(p3.get("per_target_body"))
    p3_alg = _as_map(p3.get("by_algebra_class"))

    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)
    ana_depth = _to_float(p1.get("analysis_depth_pct"), _to_float(cfg.get("analysis_depth_pct"), 75.0)) or 75.0

    # KPI cards
    kpi_cards = [
        (
            "Pre-Registered Verdict",
            _verdict_badge_html(verdict),
            f"{n_pass}/{n_tot} gates passed (scientific G2..G5: {n_sci}/4)",
        ),
        (
            f"Pillar 1: d{_fmt_num(ana_depth, 0)} s2s Sheaf",
            _fmt_num(_nested_float(p1_an, "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim"), 4),
            f"2s(NR) {_fmt_num(_nested_float(p1_an, 's2s_2step_non_returning', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)} | "
            f"uv AUROC {_fmt_num(p1_an.get('uv_normal_vs_corrupt_auroc'), 4)}",
        ),
        (
            f"Pillar 2: {pair_set} uv Transfer",
            _fmt_num(_nested_float(p2_gate_blk, "uv", "transfer_sheaf", "mean_cosine_sim"), 4),
            f"Ret {_fmt_pct(p2_gate_blk.get('uv_retention_vs_self'))} | "
            f"s2s 1s {_fmt_num(_nested_float(p2_gate_blk, 's2s_1step', 'transfer_sheaf', 'mean_cosine_sim'), 4)}",
        ),
        (
            f"Pillar 3: d{_fmt_num(ana_depth, 0)} 1s Rollout Decode",
            _fmt_num(_nested_float(p3_an, "s2s_1step", "self_sheaf_rollout_acc"), 4),
            f"X-Arch {_fmt_num(_nested_float(p3_an, 's2s_1step', 'cross_arch_transfer_rollout_acc'), 4)} | "
            f"Null {_fmt_num(_nested_float(p3_an, 's2s_1step', 'rewired_action_null_rollout_acc'), 4)}",
        ),
        (
            "Hygiene & Edge Coverage",
            f"{_fmt_num(p1.get('min_train_edge_coverage_s2s'), 2)} / {_fmt_num(p1.get('min_train_edge_coverage_uv'), 2)}",
            f"s2s/uv min cov | max_group_overlap={_fmt_num(pool_sum.get('max_group_overlap_ratio'), 4)}",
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
    for pname in sorted(set(list(pool_counts.keys()) + list(pool_sc_ids.keys()))):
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

    # s2s graph audit table
    audit_rows: list[str] = []
    for sid in sorted(s2s_audit.keys()):
        ae = _as_map(s2s_audit[sid])
        audit_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(sid))}</code></td>"
            f"<td><code>{html.escape(str(ae.get('pool') or 'N/A'))}</code></td>"
            f"<td>{html.escape(str(ae.get('algebra_class') or 'N/A'))}</td>"
            f"<td>{_fmt(ae.get('n_base_states'))}</td>"
            f"<td>{_fmt(ae.get('n_s2s_edges'))}</td>"
            f"<td>{_fmt(ae.get('n_2step_all'))}</td>"
            f"<td>{_fmt(ae.get('n_2step_non_returning'))}</td>"
            f"<td>{_fmt(ae.get('n_2step_involution'))}</td>"
            f"<td>{_fmt(ae.get('min_train_s2s_edges_per_action'))}</td>"
            "</tr>"
        )

    # Pillar 1 depth sweep table
    p1_depth_rows: list[str] = []
    for dp, dm in _sorted_depth_entries(p1_by_depth):
        p1_depth_rows.append(
            "<tr>"
            f"<td><strong>{_fmt_num(dp, 0)}%</strong></td>"
            f"<td>{_fmt_num(_nested_float(dm, 's2s_1step', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(dm, 's2s_1step', 'identity', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(dm, 's2s_1step', 'rewired_action_null', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(dm, 's2s_2step_non_returning', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(dm, 'uv_normal', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(dm, 'uv_corrupt', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(dm.get('uv_normal_vs_corrupt_auroc'), 4)}</td>"
            f"<td>{_fmt_num(dm.get('s2s_commutator_fro_mean'), 4)}</td>"
            "</tr>"
        )

    # Pillar 2 by_pair_type table
    p2_pt_order = ["cross_family", "same_family", "all_pairs", "ssm_to_transformer", "transformer_to_ssm"]
    extra_pts = [k for k in sorted(p2_by_pt.keys()) if k not in p2_pt_order]
    p2_pt_rows: list[str] = []
    for pt in p2_pt_order + extra_pts:
        bm = _as_map(p2_by_pt.get(pt))
        if not bm or (_to_int(bm.get("n_pairs"), 0) or 0) == 0:
            continue
        p2_pt_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pt)}</code></td>"
            f"<td>{_fmt(bm.get('n_pairs'))}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 'uv', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 'uv', 'target_self_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_pct(bm.get('uv_retention_vs_self'))}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 'uv', 'unaligned_donor', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 'uv', 'shuffled_gauge_null', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 's2s_1step', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_pct(bm.get('s2s_1step_retention_vs_self'))}</td>"
            f"<td>{_fmt_num(_nested_float(bm, 's2s_2step_non_returning', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(bm.get('gauge_align_test_cos'), 4)}</td>"
            "</tr>"
        )

    # Pillar 2 per_pair table
    p2_pair_rows: list[str] = []
    for pkey in sorted(p2_per_pair.keys()):
        pm = _as_map(p2_per_pair[pkey])
        p2_pair_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(pkey))}</code></td>"
            f"<td>{html.escape(str(pm.get('pair_type') or 'N/A'))}</td>"
            f"<td><code>{html.escape(str(pm.get('direction_tag') or 'N/A'))}</code></td>"
            f"<td>{_fmt_num(_nested_float(pm, 'uv', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_pct(pm.get('uv_retention_vs_self'))}</td>"
            f"<td>{_fmt_num(_nested_float(pm, 's2s_1step', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_pct(pm.get('s2s_1step_retention_vs_self'))}</td>"
            f"<td>{_fmt_num(_nested_float(pm, 's2s_2step_non_returning', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('gauge_align_train_cos'), 4)}</td>"
            f"<td>{_fmt_num(pm.get('gauge_align_test_cos'), 4)}</td>"
            "</tr>"
        )

    # Pillar 3 overall & per-body & algebra tables
    p3_overall_rows: list[str] = []
    for step_lbl, step_key in (("1-Step s2s Rollout", "s2s_1step"), ("2-Step (NR) s2s Rollout", "s2s_2step_non_returning")):
        sm = _as_map(p3_an.get(step_key))
        if not sm:
            continue
        p3_overall_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(step_lbl)}</strong></td>"
            f"<td>{_fmt_num(sm.get('self_sheaf_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('cross_arch_transfer_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('identity_no_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('rewired_action_null_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('layer0_self_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('layer0_transfer_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('native_llm_acc'), 4)}</td>"
            f"<td>{_fmt_num(sm.get('oracle_direct_stalk_ridge_acc'), 4)}</td>"
            "</tr>"
        )

    p3_body_rows: list[str] = []
    for bid in sorted(p3_per_body.keys()):
        b1 = _as_map(_as_map(p3_per_body[bid]).get("s2s_1step"))
        b2 = _as_map(_as_map(p3_per_body[bid]).get("s2s_2step_non_returning"))
        p3_body_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(bid))}</code></td>"
            f"<td>{html.escape(str(body_families.get(bid) or 'N/A'))}</td>"
            f"<td>{_fmt_num(b1.get('self_sheaf_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(b1.get('cross_arch_transfer_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(b1.get('rewired_action_null_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(b1.get('native_llm_acc'), 4)}</td>"
            f"<td>{_fmt_num(b2.get('self_sheaf_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(b2.get('cross_arch_transfer_rollout_acc'), 4)}</td>"
            "</tr>"
        )

    alg_rows: list[str] = []
    for cls_key in ("commutative", "noncommutative"):
        a1 = _as_map(p1_alg.get(cls_key))
        a2 = _as_map(_as_map(p2.get("by_algebra_class")).get(cls_key))
        a3 = _as_map(p3_alg.get(cls_key))
        if not a1 and not a2 and not a3:
            continue
        alg_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(cls_key)}</strong></td>"
            f"<td>{_fmt(a1.get('n_scenarios'))}</td>"
            f"<td>{_fmt_num(_nested_float(a1, 's2s_1step', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(a1, 's2s_2step_non_returning', 'sheaf_orthogonal', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(a1.get('s2s_commutator_fro_mean'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(a2, 'uv', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(a2, 's2s_1step', 'transfer_sheaf', 'mean_cosine_sim'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(a3, 's2s_1step', 'self_sheaf_rollout_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(a3, 's2s_1step', 'cross_arch_transfer_rollout_acc'), 4)}</td>"
            "</tr>"
        )

    caveats = _build_dynamic_caveats(summary)
    caveats_lis = "".join(
        f"<li><strong>{html.escape(h)}:</strong> {body}</li>" for h, body in caveats
    )

    fig_specs = [
        ("01_pillar1_s2s_and_uv_dynamics", "Figure 1 — Pillar 1: Lexical-Free s2s Rollout & u -> v Depth Dynamics"),
        ("02_pillar2_cross_arch_sheaf_transfer", "Figure 2 — Pillar 2: Zero-Shot Cross-Architecture Sheaf Transfer"),
        ("03_pillar3_sheaf_rollout_decoding", "Figure 3 — Pillar 3: End-to-End Latent Sheaf Rollout Task Decoding"),
        ("04_depth_algebra_and_gates", "Figure 4 — Algebraic Stratification & Pre-Registered E17C-G1..G5 Gate Scorecard"),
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
    l0_s1_str = _fmt_num(_nested_float(p1_l0, "s2s_1step", "sheaf_orthogonal", "mean_cosine_sim"), 4)
    # Keep _fmt_pm exercised cleanly for ghost.viz._common parity
    _ = _fmt_pm

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — exp17c Sheaf Transfer &amp; Rollout Pilot Report</title>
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
    <h1>Project Ghost — exp17c Cross-Architecture Sheaf Transfer &amp; Rollout Pilot Report</h1>
    <div class="meta">Schema: {schema_ver} | Analysis: {ana_ver} | Mode: {mode_str} | Manifest Sig: {sig_short} | Runtime: {runtime_s} s</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Pre-Registered Gate Summary (E17C-G1..G5)</h2>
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
    <h2>Scenario Pool Hygiene, Source Bodies &amp; s2s Graph Audit</h2>
    <div class="sub-meta">Total scenarios: {_fmt(pool_sum.get('n_total_scenarios'))} | max_group_overlap_ratio: <code>{overlap_str}</code> | Layer-0 s2s 1-step Sheaf Cos: <code>{l0_s1_str}</code></div>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Pool</th><th>Count</th><th>Scenarios (sample)</th></tr></thead>
      <tbody>{"".join(pool_rows) or '<tr><td colspan="3">No pool_summary data present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Body ID</th><th>Family</th><th>Hidden Dim</th><th>Layers</th><th>Source Model ID</th></tr></thead>
      <tbody>{"".join(model_rows) or '<tr><td colspan="5">No body metadata present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Scenario ID</th><th>Pool</th><th>Algebra</th><th>Base States</th><th>s2s Edges</th><th>2-Step All</th><th>2-Step NR</th><th>2-Step Inv</th><th>Min Train Edges/Act</th></tr></thead>
      <tbody>{"".join(audit_rows) or '<tr><td colspan="9">No s2s_graph_audit entries present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 1 — Depth Sweep (s2s Rollout &amp; u -&gt; v Corruption Collapse)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Depth</th><th>s2s 1s Sheaf</th><th>s2s 1s Id</th><th>s2s 1s Null</th><th>s2s 2s(NR) Sheaf</th><th>u-&gt;v Norm Sheaf</th><th>u-&gt;v Corr Sheaf</th><th>u-&gt;v AUROC</th><th>s2s Comm ||[Q_a,Q_b]||</th></tr></thead>
      <tbody>{"".join(p1_depth_rows) or '<tr><td colspan="9">No Pillar 1 depth data present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 2 — Zero-Shot Cross-Architecture Sheaf Transfer (d{_fmt_num(ana_depth, 0)}%)</h2>
    <div class="sub-meta">Primary gate pair set: <code>{html.escape(pair_set)}</code></div>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Pair Group</th><th>n Pairs</th><th>uv Transfer</th><th>uv Self</th><th>uv Ret.</th><th>uv Unaligned</th><th>uv Shuf. Gauge</th><th>s2s 1s Transfer</th><th>s2s 1s Ret.</th><th>s2s 2s(NR) Transfer</th><th>Gauge Align (Test)</th></tr></thead>
      <tbody>{"".join(p2_pt_rows) or '<tr><td colspan="11">No Pillar 2 pair-type summary present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Directed Pair</th><th>Pair Type</th><th>Direction Tag</th><th>uv Transfer</th><th>uv Ret.</th><th>s2s 1s Transfer</th><th>s2s 1s Ret.</th><th>s2s 2s(NR) Transfer</th><th>Gauge Align (Train)</th><th>Gauge Align (Test)</th></tr></thead>
      <tbody>{"".join(p2_pair_rows) or '<tr><td colspan="10">No Pillar 2 per-pair data present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Pillar 3 — Latent Sheaf Rollout Task Decoding &amp; Algebraic Stratification (d{_fmt_num(ana_depth, 0)}%)</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Rollout Horizon</th><th>Self Sheaf</th><th>Cross-Arch Transfer</th><th>Identity (No Rollout)</th><th>Rewired Null</th><th>Layer-0 Self</th><th>Layer-0 Transfer</th><th>Native LLM</th><th>In-Fold Stalk UB</th></tr></thead>
      <tbody>{"".join(p3_overall_rows) or '<tr><td colspan="9">No Pillar 3 overall decoding summary present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Target Body</th><th>Family</th><th>1s Self</th><th>1s X-Arch Trf</th><th>1s Rewired Null</th><th>1s Native LLM</th><th>2s(NR) Self</th><th>2s(NR) X-Arch Trf</th></tr></thead>
      <tbody>{"".join(p3_body_rows) or '<tr><td colspan="8">No Pillar 3 per-target-body data present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Algebra Class</th><th>n</th><th>s2s 1s Sheaf</th><th>s2s 2s(NR) Sheaf</th><th>s2s Comm Norm</th><th>Transfer uv</th><th>Transfer s2s 1s</th><th>1s Self Decode</th><th>1s X-Arch Decode</th></tr></thead>
      <tbody>{"".join(alg_rows) or '<tr><td colspan="9">No algebraic stratification data present.</td></tr>'}</tbody>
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


def render_all_exp17c_sheaf_transfer_artifacts(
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
        "01_pillar1_s2s_and_uv_dynamics": plot_exp17c_s2s_and_uv_dynamics(
            summary, target_dir / "01_pillar1_s2s_and_uv_dynamics.png"
        ),
        "02_pillar2_cross_arch_sheaf_transfer": plot_exp17c_cross_arch_sheaf_transfer(
            summary, target_dir / "02_pillar2_cross_arch_sheaf_transfer.png"
        ),
        "03_pillar3_sheaf_rollout_decoding": plot_exp17c_sheaf_rollout_decoding(
            summary, target_dir / "03_pillar3_sheaf_rollout_decoding.png"
        ),
        "04_depth_algebra_and_gates": plot_exp17c_depth_algebra_and_gates(
            summary, target_dir / "04_depth_algebra_and_gates.png"
        ),
    }
    report_path = render_exp17c_sheaf_transfer_html_report(
        summary, image_paths, target_dir / "report.html"
    )
    return {**image_paths, "report": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp17c summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_path",
        type=Path,
        required=True,
        help="Path to existing exp17c summary.json (read-only).",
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
    """CLI entrypoint for read-only exp17c Sheaf Transfer visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_exp17c_sheaf_transfer_artifacts(args.summary_path, args.out_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_exp17c_cross_arch_sheaf_transfer",
    "plot_exp17c_depth_algebra_and_gates",
    "plot_exp17c_s2s_and_uv_dynamics",
    "plot_exp17c_sheaf_rollout_decoding",
    "render_all_exp17c_sheaf_transfer_artifacts",
    "render_exp17c_sheaf_transfer_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
