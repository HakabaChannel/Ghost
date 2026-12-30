"""Headless P-6 visualization and standalone HTML report builder for ``exp17d_sheaf_steer``.

Renders 4 high-resolution (300 DPI) Okabe-Ito colorblind-safe figures and a
self-contained base64-embedded ``report.html`` strictly from ``summary.json``
(read-only).

Hard invariants (INV-1 / P-6):
- Forces ``matplotlib.use("Agg")`` before importing ``pyplot``.
- ZERO imports from ``ghost.worlds``, ``ghost.probe``, ``scipy``, ``pickle``,
  ``torch``, or ``transformers``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- 100% dynamic data binding from ``summary.json`` (no hardcoded model names,
  scenario names, run numbers, or static verdict prose).
- Signed-zero normalization (``-0.000``, ``-0.00``, ``-0.0%`` never appear).
- Graceful fallback placeholders for empty, minimal, or legacy payloads.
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

import matplotlib.gridspec as gridspec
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


def _short_label(raw: str, max_len: int = 28) -> str:
    text = str(raw).replace("__", " / ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _fmt_pct(val: Any, digits: int = 1, none_str: str = "N/A") -> str:
    fv = _to_float(val)
    if fv is None:
        return none_str
    return _clean_text_zero(f"{_fmt_num(fv * 100.0, digits)}%")


def _fmt_sci_or_num(val: Any, digits: int = 4, none_str: str = "N/A") -> str:
    fv = _to_float(val)
    if fv is None:
        return none_str
    if fv == 0.0:
        return "0.0"
    if abs(fv) < 1e-3 or abs(fv) >= 1e4:
        return _clean_text_zero(f"{fv:.2e}")
    return _fmt_num(fv, digits)


def _parse_alpha_tag(tag: str) -> float | None:
    raw = str(tag).strip()
    if not raw:
        return None
    if raw.startswith("a") and len(raw) > 1 and (raw[1].isdigit() or raw[1] == "m"):
        raw = raw[1:]
    if raw.startswith("m"):
        raw = "-" + raw[1:]
    raw = raw.replace("p", ".")
    return _to_float(raw)


def _draw_placeholder(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8, color=_OI_DARK)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.0,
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
            if str(k) != "E17D-G1" and _as_map(g).get("passed") is True
        )
    return gates_map, verdict, n_passed, n_total, n_sci_raw


def _verdict_color(verdict: str) -> str:
    v = str(verdict).upper()
    if v in ("STRONG_GO", "GO", "PASS"):
        return _OI_GREEN
    if v in ("PARTIAL_GO",):
        return _OI_ORANGE
    if v in ("PIVOT", "INVALID", "NO_GO", "FAIL"):
        return _OI_VERMILION
    return _OI_SLATE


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


def _pair_direction_info(
    pair_key: str,
    body_families: Mapping[str, Any],
) -> tuple[str, str]:
    """Return ``(pair_type, direction_label)`` dynamically from ``body_families``."""
    if "->" not in pair_key:
        return "unknown", "unknown"
    donor, target = pair_key.split("->", 1)
    src_fam = str(body_families.get(donor) or "").strip().lower()
    dst_fam = str(body_families.get(target) or "").strip().lower()
    if src_fam and dst_fam:
        ptype = "same_family" if src_fam == dst_fam else "cross_family"
        return ptype, f"{src_fam} -> {dst_fam}"
    return "unknown", "unknown"


def _discover_cross_family_directions(mode_a_by_group: Mapping[str, Any]) -> list[str]:
    dirs: list[str] = []
    for k in sorted(mode_a_by_group.keys()):
        ks = str(k)
        if "_to_" in ks:
            parts = ks.split("_to_", 1)
            if parts[0] and parts[1] and parts[0] != parts[1]:
                dirs.append(ks)
    return dirs


def _gate_observed_summary(gate_key: str, summary: Mapping[str, Any]) -> str:
    """Dynamically synthesize concise observed metrics for each pre-registered gate."""
    hyg = _as_map(summary.get("hygiene"))
    mode_a = _as_map(summary.get("mode_a"))
    mode_a_grp = _as_map(summary.get("mode_a_by_group"))
    cf_sec = _as_map(mode_a_grp.get("cross_family")) or mode_a
    mode_b = _as_map(summary.get("mode_b"))

    gk = str(gate_key)
    if gk == "E17D-G1":
        hdiff = _fmt_sci_or_num(hyg.get("max_hook_logit_abs_diff"), 4)
        cos = _fmt_num(hyg.get("min_shard_cosine"), 4)
        ov = _fmt_num(hyg.get("max_group_overlap_ratio"), 2)
        cov = _fmt_num(hyg.get("min_train_edge_coverage_s2s"), 2)
        omf = _fmt_num(_nested_float(mode_a, "oracle_subspace_k8", "margin_flip"), 3, signed=True)
        oacc = _fmt_num(_nested_float(mode_a, "oracle_subspace_k8", "flip_target_cand_acc"), 3)
        bacc = _fmt_num(_nested_float(mode_a, "no_intervention", "flip_target_cand_acc"), 3)
        return _clean_text_zero(
            f"hdiff={hdiff}, cos={cos}, ov={ov}, cov={cov}, orc_mf={omf}, orc_acc={oacc} vs base={bacc}"
        )
    if gk == "E17D-G2":
        smf = _fmt_num(_nested_float(mode_a, "self_sheaf", "margin_flip"), 3, signed=True)
        rmf = _fmt_num(_nested_float(mode_a, "rewired_action_null", "margin_flip"), 3, signed=True)
        rnd = _fmt_num(_nested_float(mode_a, "norm_matched_random", "margin_flip"), 3, signed=True)
        l0 = _fmt_num(_nested_float(mode_a, "layer0_donor_transfer", "margin_flip"), 3, signed=True)
        sacc = _fmt_num(_nested_float(mode_a, "self_sheaf", "flip_target_cand_acc"), 3)
        racc = _fmt_num(_nested_float(mode_a, "rewired_action_null", "flip_target_cand_acc"), 3)
        return _clean_text_zero(
            f"self_mf={smf} (rew={rmf}, rnd={rnd}, l0={l0}) | acc={sacc} vs rew={racc}"
        )
    if gk == "E17D-G3":
        xmf = _fmt_num(_nested_float(cf_sec, "cross_arch_transfer", "margin_flip"), 3, signed=True)
        umf = _fmt_num(_nested_float(cf_sec, "unaligned_donor", "margin_flip"), 3, signed=True)
        shf = _fmt_num(_nested_float(cf_sec, "shuffled_gauge_null", "margin_flip"), 3, signed=True)
        rew = _fmt_num(_nested_float(cf_sec, "rewired_action_null", "margin_flip"), 3, signed=True)
        xacc = _fmt_num(_nested_float(cf_sec, "cross_arch_transfer", "flip_target_cand_acc"), 3)
        sacc = _fmt_num(_nested_float(cf_sec, "shuffled_gauge_null", "flip_target_cand_acc"), 3)
        return _clean_text_zero(
            f"xarch_mf={xmf} (unalg={umf}, shuf={shf}, rew={rew}) | acc={xacc} vs shuf={sacc}"
        )
    if gk == "E17D-G4":
        bacc = _fmt_num(_nested_float(mode_b, "no_intervention", "target_cand_acc"), 3)
        macc = _fmt_num(_nested_float(mode_b, "mean_shift_only", "target_cand_acc"), 3)
        sacc = _fmt_num(_nested_float(mode_b, "self_sheaf_repair", "target_cand_acc"), 3)
        xacc = _fmt_num(_nested_float(mode_b, "cross_arch_transfer_repair", "target_cand_acc"), 3)
        xlpg = _fmt_num(
            _nested_float(mode_b, "cross_arch_transfer_repair", "target_logprob_gain"),
            3,
            signed=True,
        )
        return _clean_text_zero(
            f"base={bacc}, mshift={macc}, self={sacc}, xarch={xacc}, xarch_lpg={xlpg}"
        )
    if gk == "E17D-G5":
        dirs = _discover_cross_family_directions(mode_a_grp)
        dir_parts = [
            f"{d}={_fmt_num(_nested_float(mode_a_grp, d, 'cross_arch_transfer', 'margin_flip'), 2, signed=True)}"
            for d in dirs
        ]
        ent_a = _fmt_num(_nested_float(cf_sec, "cross_arch_transfer", "entropy_shift_abs"), 3)
        ent_b = _fmt_num(
            _nested_float(mode_b, "cross_arch_transfer_repair", "entropy_shift_abs"), 3
        )
        dir_str = ", ".join(dir_parts) if dir_parts else "dirs=0"
        return _clean_text_zero(f"{dir_str} | dEnt(A/B)={ent_a}/{ent_b}")

    ge = _as_map(_as_map(_as_map(summary.get("gates")).get("gates")).get(gk))
    checks = _as_map(ge.get("checks"))
    if checks:
        n_ok = sum(1 for v in checks.values() if v is True)
        return f"checks_passed={n_ok}/{len(checks)}"
    return "—"


def _gate_checks_summary(gate_entry: Mapping[str, Any]) -> tuple[int, int, list[str]]:
    checks = _as_map(gate_entry.get("checks"))
    n_tot = len(checks)
    n_ok = sum(1 for v in checks.values() if v is True)
    failed = sorted(str(k) for k, v in checks.items() if v is not True)
    return n_ok, n_tot, failed


# ---------------------------------------------------------------------------
# Figure 1: Mode A Causal Steering (1-Step, Directed Pairs, & 2-Step Bonus)
# ---------------------------------------------------------------------------


def plot_exp17d_mode_a_causal_steering(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Mode A 1-step steering (left), directed pairs (top-right), and 2-step bonus (bottom-right)."""
    out = _ensure_parent(output_path)
    mode_a = _as_map(summary.get("mode_a"))
    mode_a_grp = _as_map(summary.get("mode_a_by_group"))
    cf_sec = _as_map(mode_a_grp.get("cross_family")) or mode_a
    mode_a_pair = _as_map(summary.get("mode_a_by_pair"))
    mode_a2s = _as_map(summary.get("mode_a2s"))
    body_families = _as_map(summary.get("body_families"))
    cfg = _as_map(summary.get("config"))
    k_main = _to_int(cfg.get("stalk_dim"), 8) or 8
    k_alt = _to_int(cfg.get("alt_stalk_dim"), 16) or 16
    p_alpha = _to_float(cfg.get("primary_alpha"), 1.0) or 1.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig = plt.figure(figsize=(17.6, 8.2), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.26)
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.08, 1.0], hspace=0.14
    )
    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[1.12, 1.0], hspace=0.62
    )
    ax_mf = fig.add_subplot(gs_left[0])
    ax_acc = fig.add_subplot(gs_left[1], sharex=ax_mf)
    ax_pair = fig.add_subplot(gs_right[0])
    ax_2s = fig.add_subplot(gs_right[1])
    fig.subplots_adjust(top=0.88, bottom=0.17, left=0.055, right=0.98)

    # ---- Left panels (A1/A2): Mode A 1-step margin_flip & flip_target_cand_acc ----
    cond_specs: list[tuple[str, str, Mapping[str, Any], str]] = [
        ("Oracle\nFull", "oracle_full", mode_a, _OI_DARK),
        (f"Oracle\nSub k={k_main}", "oracle_subspace_k8", mode_a, _OI_GREEN),
        ("Self\nSheaf", "self_sheaf", mode_a, _OI_BLUE),
        ("X-Arch\nTransfer", "cross_arch_transfer", cf_sec, _OI_SKY),
        ("Unaligned\nDonor", "unaligned_donor", cf_sec, _OI_ORANGE),
        ("Shuffled\nGauge", "shuffled_gauge_null", cf_sec, _OI_PURPLE),
        ("Rewired\nNull", "rewired_action_null", mode_a, _OI_VERMILION),
        ("Layer-0\nDonor", "layer0_donor_transfer", cf_sec, _OI_SLATE),
        ("Norm-Match\nRandom", "norm_matched_random", mode_a, _OI_MUTED),
        ("No\nInterv.", "no_intervention", mode_a, "#cbd5e1"),
    ]
    mf_vals = [_nested_float(sec, ckey, "margin_flip") for _, ckey, sec, _ in cond_specs]
    acc_vals = [_nested_float(sec, ckey, "flip_target_cand_acc") for _, ckey, sec, _ in cond_specs]

    k16_map: dict[int, tuple[float | None, float | None]] = {
        1: (
            _nested_float(mode_a, "oracle_subspace_k16", "margin_flip"),
            _nested_float(mode_a, "oracle_subspace_k16", "flip_target_cand_acc"),
        ),
        2: (
            _nested_float(mode_a, "self_sheaf_k16", "margin_flip"),
            _nested_float(mode_a, "self_sheaf_k16", "flip_target_cand_acc"),
        ),
        3: (
            _nested_float(cf_sec, "cross_arch_transfer_k16", "margin_flip"),
            _nested_float(cf_sec, "cross_arch_transfer_k16", "flip_target_cand_acc"),
        ),
    }

    has_left = any(v is not None for v in mf_vals + acc_vals)
    if not has_left:
        _draw_placeholder(
            ax_mf,
            f"(A) Mode A 1-Step Causal Steering (alpha={_fmt_num(p_alpha, 1)})",
            "No Mode A margin_flip metrics available in summary.json",
        )
        _draw_placeholder(
            ax_acc,
            "Mode A 1-Step Flip Target Accuracy",
            "No Mode A flip_target_cand_acc metrics available in summary.json",
        )
    else:
        xc = np.arange(len(cond_specs), dtype=np.float64)
        cols = [c[3] for c in cond_specs]
        bars_mf = ax_mf.bar(
            xc,
            [v if v is not None else 0.0 for v in mf_vals],
            width=0.66,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.6,
            zorder=3,
        )
        k16_mf_pts = [(idx, kv[0]) for idx, kv in k16_map.items() if kv[0] is not None]
        if k16_mf_pts:
            ax_mf.scatter(
                [p[0] for p in k16_mf_pts],
                [p[1] for p in k16_mf_pts],
                marker="D",
                s=46,
                facecolor="white",
                edgecolor=_OI_VERMILION,
                linewidth=1.5,
                label=f"Alt stalk dim k={k_alt}",
                zorder=6,
            )

        all_mf = [v for v in mf_vals if v is not None] + [p[1] for p in k16_mf_pts]
        y_lo = min(0.0, min(all_mf, default=0.0))
        y_hi = max(0.5, max(all_mf, default=1.0))
        y_sp = max(y_hi - y_lo, 0.5)
        for bar, rv in zip(bars_mf, mf_vals):
            if rv is None:
                continue
            is_neg = rv < 0.0
            pad = -0.032 * y_sp if is_neg else 0.025 * y_sp
            ax_mf.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + pad,
                _fmt_num(rv, 2, signed=True),
                ha="center",
                va="top" if is_neg else "bottom",
                fontsize=6.9,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )

        ax_mf.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_mf.set_ylim(y_lo - (0.18 * y_sp if y_lo < 0.0 else 0.06), y_hi + 0.30 * y_sp)
        ax_mf.set_ylabel("Margin-Flip (nats)", fontsize=9.2, fontweight="bold", labelpad=5)
        ax_mf.set_title(
            f"(A) Mode A 1-Step Causal Steering (alpha={_fmt_num(p_alpha, 1)}, k={k_main} vs k={k_alt})",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_mf.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_mf.spines["top"].set_visible(False)
        ax_mf.spines["right"].set_visible(False)
        plt.setp(ax_mf.get_xticklabels(), visible=False)

        # k=8 vs k=16 callout box
        callout_lines = [
            f"k={k_main} vs k={k_alt} (Margin-Flip):",
            f"  Self : {_fmt_num(mf_vals[2], 2, signed=True)} / {_fmt_num(k16_map[2][0], 2, signed=True)}",
            f"  XArch: {_fmt_num(mf_vals[3], 2, signed=True)} / {_fmt_num(k16_map[3][0], 2, signed=True)}",
            f"  Oracl: {_fmt_num(mf_vals[1], 2, signed=True)} / {_fmt_num(k16_map[1][0], 2, signed=True)}",
        ]
        ax_mf.text(
            0.985,
            0.96,
            _clean_text_zero("\n".join(callout_lines)),
            transform=ax_mf.transAxes,
            ha="right",
            va="top",
            fontsize=6.9,
            color=_OI_DARK,
            family="monospace",
            bbox={
                "boxstyle": "round,pad=0.34",
                "facecolor": "#f0f9ff",
                "edgecolor": _OI_BLUE,
                "linewidth": 0.85,
                "alpha": 0.95,
            },
            zorder=8,
        )
        if k16_mf_pts:
            ax_mf.legend(loc="upper center", bbox_to_anchor=(0.54, 0.98), fontsize=7.2, frameon=True)

        # Bottom-left subplot: Flip Target Candidate Accuracy
        bars_acc = ax_acc.bar(
            xc,
            [v if v is not None else 0.0 for v in acc_vals],
            width=0.66,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.6,
            zorder=3,
        )
        k16_acc_pts = [(idx, kv[1]) for idx, kv in k16_map.items() if kv[1] is not None]
        if k16_acc_pts:
            ax_acc.scatter(
                [p[0] for p in k16_acc_pts],
                [p[1] for p in k16_acc_pts],
                marker="D",
                s=46,
                facecolor="white",
                edgecolor=_OI_VERMILION,
                linewidth=1.5,
                zorder=6,
            )
        base_acc_v = acc_vals[-1]
        if base_acc_v is not None:
            ax_acc.axhline(
                base_acc_v,
                color=_OI_SLATE,
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                zorder=2,
            )
        all_acc = [v for v in acc_vals if v is not None] + [p[1] for p in k16_acc_pts]
        acc_hi = max(0.35, max(all_acc, default=1.0))
        for bar, rv in zip(bars_acc, acc_vals):
            if rv is None:
                continue
            ax_acc.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(rv, 0.0) + 0.022,
                _fmt_num(rv, 3),
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )
        ax_acc.set_ylim(0.0, min(1.22, acc_hi + 0.22))
        ax_acc.set_xticks(xc)
        ax_acc.set_xticklabels([c[0] for c in cond_specs], fontsize=7.5, fontweight="bold")
        ax_acc.set_ylabel("Flip Target Cand. Acc", fontsize=9.2, fontweight="bold", labelpad=5)
        ax_acc.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)

    # ---- Top-right panel (B): Directed pair horizontal bars (mode_a_by_pair) ----
    pair_rows: list[tuple[str, str, str, float | None, float | None]] = []
    for pkey, raw in mode_a_pair.items():
        pm = _as_map(raw)
        if not pm:
            continue
        ptype, dlabel = _pair_direction_info(str(pkey), body_families)
        xa_mf = _nested_float(pm, "cross_arch_transfer", "margin_flip")
        rw_mf = _nested_float(pm, "rewired_action_null", "margin_flip")
        if xa_mf is not None:
            pair_rows.append((str(pkey), ptype, dlabel, xa_mf, rw_mf))

    pair_rows.sort(key=lambda r: (0 if r[1] == "cross_family" else 1, r[2], r[0]))
    if not pair_rows:
        _draw_placeholder(
            ax_pair,
            "(B) Directed Donor -> Target Pair Margin-Flip",
            "No mode_a_by_pair transfer metrics available in summary.json",
        )
    else:
        rows_rev = list(reversed(pair_rows))
        yp = np.arange(len(rows_rev), dtype=np.float64)
        dir_color_map: dict[str, str] = {}
        cf_palette = (_OI_BLUE, _OI_VERMILION, _OI_GREEN, _OI_PURPLE, _OI_ORANGE, _OI_SKY)
        bar_cols: list[str] = []
        for _, ptype, dlabel, _, _ in rows_rev:
            if ptype == "same_family":
                dir_color_map[dlabel] = _OI_SLATE
            elif dlabel not in dir_color_map:
                cf_used = sum(1 for k, c in dir_color_map.items() if c != _OI_SLATE)
                dir_color_map[dlabel] = cf_palette[cf_used % len(cf_palette)]
            bar_cols.append(dir_color_map[dlabel])

        xa_vals = [r[3] if r[3] is not None else 0.0 for r in rows_rev]
        rw_vals = [r[4] for r in rows_rev]
        bars_p = ax_pair.barh(
            yp,
            xa_vals,
            height=0.60,
            color=bar_cols,
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
        )
        rw_pts = [(v, y) for v, y in zip(rw_vals, yp) if v is not None]
        if rw_pts:
            ax_pair.scatter(
                [p[0] for p in rw_pts],
                [p[1] for p in rw_pts],
                marker="|",
                s=110,
                linewidths=2.0,
                color=_OI_DARK,
                label="Rewired Null",
                zorder=6,
            )

        all_px = xa_vals + [p[0] for p in rw_pts]
        x_lo = min(0.0, min(all_px, default=0.0))
        x_hi = max(0.5, max(all_px, default=1.0))
        x_sp = max(x_hi - x_lo, 0.5)
        for bar, rv in zip(bars_p, xa_vals):
            is_neg = rv < 0.0
            pad = -0.025 * x_sp if is_neg else 0.025 * x_sp
            ax_pair.text(
                rv + pad,
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_num(rv, 2, signed=True),
                ha="right" if is_neg else "left",
                va="center",
                fontsize=6.9,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )

        ax_pair.axvline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_pair.set_yticks(yp)
        ax_pair.set_yticklabels(
            [f"{_short_label(r[0], 32)}" for r in rows_rev],
            fontsize=7.2,
            fontweight="bold",
        )
        ax_pair.set_xlim(x_lo - (0.18 * x_sp if x_lo < 0.0 else 0.05), x_hi + 0.24 * x_sp)
        ax_pair.set_xlabel("Cross-Arch Transfer Margin-Flip (nats)", fontsize=8.8, fontweight="bold")
        ax_pair.set_title(
            "(B) Directed Pair Steering by Family Direction",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_pair.grid(True, axis="x", linestyle="--", alpha=0.32, zorder=0)
        ax_pair.spines["top"].set_visible(False)
        ax_pair.spines["right"].set_visible(False)

        leg_handles = [
            mpatches.Patch(facecolor=col, edgecolor="#0f172a", label=dlbl)
            for dlbl, col in dir_color_map.items()
        ]
        if rw_pts:
            leg_handles.append(
                plt.Line2D([0], [0], marker="|", color=_OI_DARK, linestyle="None", markersize=8, markeredgewidth=2.0, label="Rewired Null")
            )
        ax_pair.legend(
            handles=leg_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=min(len(leg_handles), 2),
            fontsize=6.9,
            frameon=True,
            facecolor="white",
        )

    # ---- Bottom-right panel (C): Mode A 2-Step Compositional Bonus ----
    specs_2s = [
        (f"Oracle\nSub k={k_main}", "oracle_subspace_k8", _OI_GREEN),
        ("Self\n2-Step", "self_2step", _OI_BLUE),
        ("X-Arch\n2-Step", "cross_arch_transfer_2step", _OI_SKY),
        ("Shuffled\n2-Step", "shuffled_gauge_null_2step", _OI_PURPLE),
        ("Rewired\n2-Step", "rewired_action_null_2step", _OI_VERMILION),
    ]
    mf_2s = [_nested_float(mode_a2s, k, "margin_flip") for _, k, _ in specs_2s]
    acc_2s = [_nested_float(mode_a2s, k, "flip_target_cand_acc") for _, k, _ in specs_2s]
    if not any(v is not None for v in mf_2s):
        _draw_placeholder(
            ax_2s,
            "(C) Mode A 2-Step Compositional Bonus (Q_b Q_a)",
            "No Mode A 2-step metrics available in summary.json",
        )
    else:
        x2 = np.arange(len(specs_2s), dtype=np.float64)
        bars_2s = ax_2s.bar(
            x2,
            [v if v is not None else 0.0 for v in mf_2s],
            width=0.60,
            color=[s[2] for s in specs_2s],
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
        )
        all_2 = [v for v in mf_2s if v is not None]
        y2_lo = min(0.0, min(all_2, default=0.0))
        y2_hi = max(0.5, max(all_2, default=1.0))
        y2_sp = max(y2_hi - y2_lo, 0.5)
        for bar, mf_v, ac_v in zip(bars_2s, mf_2s, acc_2s):
            if mf_v is None:
                continue
            is_neg = mf_v < 0.0
            pad = -0.035 * y2_sp if is_neg else 0.028 * y2_sp
            lbl = _fmt_num(mf_v, 2, signed=True)
            if ac_v is not None:
                lbl += f"\n({ _fmt_num(ac_v, 2) })"
            ax_2s.text(
                bar.get_x() + bar.get_width() / 2.0,
                mf_v + pad,
                _clean_text_zero(lbl),
                ha="center",
                va="top" if is_neg else "bottom",
                fontsize=6.7,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )

        ax_2s.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_2s.set_ylim(y2_lo - (0.26 * y2_sp if y2_lo < 0.0 else 0.06), y2_hi + 0.36 * y2_sp)
        ax_2s.set_xticks(x2)
        ax_2s.set_xticklabels([s[0] for s in specs_2s], fontsize=7.6, fontweight="bold")
        ax_2s.set_ylabel("2-Step Margin-Flip (nats)", fontsize=8.8, fontweight="bold")
        ax_2s.set_title(
            "(C) Mode A 2-Step Compositional Bonus (value + flip acc)",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_2s.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_2s.spines["top"].set_visible(False)
        ax_2s.spines["right"].set_visible(False)

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17d Mode A — Zero-Shot Cross-Architecture Causal State Steering  |  Verdict: {gate_str}"
        ),
        fontsize=12.4,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Mode B Live Action-Prompt Repair & Per-Body / Algebra Breakdown
# ---------------------------------------------------------------------------


def plot_exp17d_mode_b_live_repair(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Mode B live repair accuracy/logprob gain (left) and per-body & algebra breakdown (right)."""
    out = _ensure_parent(output_path)
    mode_b = _as_map(summary.get("mode_b"))
    mode_b_body = _as_map(summary.get("mode_b_by_target_body"))
    mode_b_alg = _as_map(summary.get("mode_b_by_algebra"))
    body_families = _as_map(summary.get("body_families"))
    cfg = _as_map(summary.get("config"))
    p_alpha = _to_float(cfg.get("primary_alpha"), 1.0) or 1.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig = plt.figure(figsize=(17.6, 8.0), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.22)
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.0, 1.0], hspace=0.14
    )
    ax_acc = fig.add_subplot(gs_left[0])
    ax_lpg = fig.add_subplot(gs_left[1], sharex=ax_acc)
    ax_r = fig.add_subplot(outer[1])
    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.055, right=0.98)

    # ---- Left panels (A1/A2): Mode B target_cand_acc & target_logprob_gain ----
    cond_specs = [
        ("No\nInterv.", "no_intervention", "#cbd5e1"),
        ("Mean\nShift", "mean_shift_only", _OI_SLATE),
        ("Stalk\nSelf (B1)", "stalk_only_self", _OI_ORANGE),
        ("Stalk\nXArch (B1)", "stalk_only_transfer", "#f59e0b"),
        ("Self\nRepair (B2)", "self_sheaf_repair", _OI_BLUE),
        ("X-Arch\nRepair (B2)", "cross_arch_transfer_repair", _OI_SKY),
        ("Rewired\nRepair", "rewired_action_null_repair", _OI_VERMILION),
        ("Shuffled\nRepair", "shuffled_gauge_null_repair", _OI_PURPLE),
        ("Random\nRepair", "norm_matched_random_repair", _OI_MUTED),
        ("Oracle\nSub", "oracle_subspace_repair", _OI_GREEN),
        ("Oracle\nFull", "oracle_full_repair", _OI_DARK),
    ]
    acc_vs = [_nested_float(mode_b, ckey, "target_cand_acc") for _, ckey, _ in cond_specs]
    lpg_vs = [_nested_float(mode_b, ckey, "target_logprob_gain") for _, ckey, _ in cond_specs]

    if not any(v is not None for v in acc_vs + lpg_vs):
        _draw_placeholder(
            ax_acc,
            f"(A) Mode B Live Action-Prompt Repair (alpha={_fmt_num(p_alpha, 1)})",
            "No Mode B target_cand_acc metrics available in summary.json",
        )
        _draw_placeholder(
            ax_lpg,
            "Mode B Target Log-Prob Gain",
            "No Mode B target_logprob_gain metrics available in summary.json",
        )
    else:
        xc = np.arange(len(cond_specs), dtype=np.float64)
        cols = [c[2] for c in cond_specs]

        b_acc = ax_acc.bar(
            xc,
            [v if v is not None else 0.0 for v in acc_vs],
            width=0.68,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
        )
        if acc_vs[0] is not None:
            ax_acc.axhline(acc_vs[0], color=_OI_SLATE, linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
        if acc_vs[1] is not None:
            ax_acc.axhline(acc_vs[1], color=_OI_ORANGE, linestyle=":", linewidth=1.2, alpha=0.9, zorder=2)

        acc_hi = max(0.35, max((v for v in acc_vs if v is not None), default=1.0))
        for bar, rv in zip(b_acc, acc_vs):
            if rv is None:
                continue
            ax_acc.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(rv, 0.0) + 0.020,
                _fmt_num(rv, 3),
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )

        ax_acc.set_ylim(0.0, min(1.22, acc_hi + 0.22))
        ax_acc.set_ylabel("Target Cand. Acc", fontsize=9.2, fontweight="bold", labelpad=5)
        ax_acc.set_title(
            f"(A) Mode B Live Action-Prompt Repair: Formula B1 OFAT vs Formula B2 (alpha={_fmt_num(p_alpha, 1)})",
            fontsize=10.0,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_acc.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        plt.setp(ax_acc.get_xticklabels(), visible=False)

        b_lpg = ax_lpg.bar(
            xc,
            [v if v is not None else 0.0 for v in lpg_vs],
            width=0.68,
            color=cols,
            edgecolor="#0f172a",
            linewidth=0.55,
            zorder=3,
        )
        all_lpg = [v for v in lpg_vs if v is not None]
        y_lo = min(0.0, min(all_lpg, default=0.0))
        y_hi = max(0.4, max(all_lpg, default=1.0))
        y_sp = max(y_hi - y_lo, 0.4)
        for bar, rv in zip(b_lpg, lpg_vs):
            if rv is None:
                continue
            is_neg = rv < 0.0
            pad = -0.032 * y_sp if is_neg else 0.025 * y_sp
            ax_lpg.text(
                bar.get_x() + bar.get_width() / 2.0,
                rv + pad,
                _fmt_num(rv, 2, signed=True),
                ha="center",
                va="top" if is_neg else "bottom",
                fontsize=6.5,
                fontweight="bold",
                color=_OI_DARK,
                zorder=7,
            )

        ax_lpg.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_lpg.set_ylim(y_lo - (0.20 * y_sp if y_lo < 0.0 else 0.06), y_hi + 0.28 * y_sp)
        ax_lpg.set_xticks(xc)
        ax_lpg.set_xticklabels([c[0] for c in cond_specs], fontsize=7.0, fontweight="bold")
        ax_lpg.set_ylabel("Target Log-Prob Gain", fontsize=9.2, fontweight="bold", labelpad=5)
        ax_lpg.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_lpg.spines["top"].set_visible(False)
        ax_lpg.spines["right"].set_visible(False)

    # ---- Right panel (B): Per-target-body & algebra Mode B accuracy breakdown ----
    cats: list[tuple[str, Mapping[str, Any]]] = []
    for bid in sorted(mode_b_body.keys()):
        bm = _as_map(mode_b_body[bid])
        if bm:
            fam = str(body_families.get(bid) or "")
            lbl = f"{_short_label(bid, 14)}\n({fam})" if fam else _short_label(bid, 16)
            cats.append((lbl, bm))
    n_body_cats = len(cats)
    for akey, albl in (("commutative", "Commutative\n(Algebra)"), ("noncommutative", "Non-Comm.\n(Algebra)")):
        am = _as_map(mode_b_alg.get(akey))
        if am:
            cats.append((albl, am))

    if not cats:
        _draw_placeholder(
            ax_r,
            "(B) Per-Body & Algebra Mode B Accuracy Breakdown",
            "No mode_b_by_target_body or mode_b_by_algebra metrics available",
        )
    else:
        xr = np.arange(len(cats), dtype=np.float64)
        bar_specs = [
            ("No Interv.", "no_intervention", _OI_MUTED),
            ("Mean Shift Only", "mean_shift_only", _OI_ORANGE),
            ("Self Repair (B2)", "self_sheaf_repair", _OI_BLUE),
            ("X-Arch Repair (B2)", "cross_arch_transfer_repair", _OI_GREEN),
        ]
        bw = 0.19
        max_h = 0.35
        for s_idx, (slbl, skey, scol) in enumerate(bar_specs):
            off = (s_idx - 1.5) * bw
            raw_vs = [_nested_float(c[1], skey, "target_cand_acc") for c in cats]
            hs = [v if v is not None else 0.0 for v in raw_vs]
            max_h = max(max_h, max(hs, default=0.0))
            bars = ax_r.bar(
                xr + off,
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
                    max(rv, 0.0) + 0.016,
                    _fmt_num(rv, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold" if s_idx >= 2 else "normal",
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
                alpha=0.85,
                zorder=2,
            )

        ax_r.set_ylim(0.0, min(1.25, max_h + 0.25))
        ax_r.set_xticks(xr)
        ax_r.set_xticklabels([c[0] for c in cats], fontsize=7.8, fontweight="bold")
        ax_r.set_ylabel("Mode B Target Candidate Accuracy", fontsize=9.4, fontweight="bold", labelpad=5)
        ax_r.set_title(
            "(B) Per-Target-Body & Algebra Mode B Repair Breakdown",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_r.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=2,
            fontsize=7.8,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17d Mode B — Live Action-Prompt Repair (Offset Removal + Stalk Steering)  |  Verdict: {gate_str}"
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.96,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Dose-Response Alpha Sweep & Base-Readout Stratification
# ---------------------------------------------------------------------------


def _extract_alpha_curve(
    alpha_sweep: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    cond_key: str,
    metric_key: str,
) -> tuple[list[float], list[float]]:
    """Build sorted ``(alphas, values)`` prepending ``alpha=0.0`` from ``no_intervention``."""
    pts: dict[float, float] = {}
    no_int_map = _as_map(alpha_sweep.get("no_intervention"))
    zero_entry = None
    for tk, raw in no_int_map.items():
        av = _parse_alpha_tag(str(tk))
        if av is not None and abs(av) <= 1e-9:
            zero_entry = _as_map(raw)
            break
    if zero_entry is None:
        zero_entry = _as_map(base_metrics.get("no_intervention"))

    z_val = _to_float(zero_entry.get(metric_key)) if zero_entry else None
    if z_val is not None:
        pts[0.0] = z_val

    cond_map = _as_map(alpha_sweep.get(cond_key))
    for tk, raw in cond_map.items():
        av = _parse_alpha_tag(str(tk))
        mv = _to_float(_as_map(raw).get(metric_key))
        if av is not None and mv is not None:
            pts[av] = mv

    if len(pts) <= (1 if 0.0 in pts else 0):
        return [], []
    xs = sorted(pts.keys())
    return xs, [pts[x] for x in xs]


def plot_exp17d_alpha_sweep_and_readout_stratification(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Mode A dose-response alpha sweep + entropy safety (left) and readout stratification (right)."""
    out = _ensure_parent(output_path)
    mode_a = _as_map(summary.get("mode_a"))
    alpha_sweep = _as_map(summary.get("mode_a_alpha_sweep"))
    strat = _as_map(summary.get("readout_stratification"))
    cfg = _as_map(summary.get("config"))
    max_ent = _to_float(cfg.get("gate_max_entropy_shift"), 1.5) or 1.5
    p_alpha = _to_float(cfg.get("primary_alpha"), 1.0) or 1.0
    _, verdict, n_pass, n_tot, _ = _get_gate_bundle(summary)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.8, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(wspace=0.30, top=0.84, bottom=0.22, left=0.06, right=0.97)

    # ---- Left panel (A): Dose-response alpha sweep (Margin-Flip + Entropy Shift) ----
    curve_specs = [
        ("Self Sheaf", "self_sheaf", _OI_BLUE, "o"),
        ("Cross-Arch Transfer", "cross_arch_transfer", _OI_GREEN, "s"),
        ("Rewired Action Null", "rewired_action_null", _OI_VERMILION, "^"),
    ]
    mf_series = [
        (lbl, col, mrk, *_extract_alpha_curve(alpha_sweep, mode_a, ckey, "margin_flip"))
        for lbl, ckey, col, mrk in curve_specs
    ]
    ent_series = [
        (lbl, col, mrk, *_extract_alpha_curve(alpha_sweep, mode_a, ckey, "entropy_shift_abs"))
        for lbl, ckey, col, mrk in curve_specs
    ]
    has_sweep = any(len(s[3]) >= 2 for s in mf_series)

    if not has_sweep:
        _draw_placeholder(
            ax_l,
            "(A) Mode A Dose-Response Alpha Sweep & Fluency Safety",
            "No mode_a_alpha_sweep data available in summary.json",
        )
    else:
        ax_ent = ax_l.twinx()
        all_xs: set[float] = set()
        all_mf: list[float] = []
        all_ent: list[float] = [max_ent]
        handles: list[Any] = []

        for s_idx, (lbl, col, mrk, xs, ys) in enumerate(mf_series):
            if not xs:
                continue
            all_xs.update(xs)
            all_mf.extend(ys)
            lw_s = 3.2 if s_idx == 0 else 2.0
            ms_s = 7.4 if s_idx == 0 else 5.6
            (line,) = ax_l.plot(
                xs,
                ys,
                color=col,
                linestyle="-",
                marker=mrk,
                linewidth=lw_s,
                markersize=ms_s,
                alpha=0.88 if s_idx == 0 else 0.96,
                label=f"{lbl} (Margin-Flip)",
                zorder=4 + s_idx,
            )
            handles.append(line)

        for lbl, col, mrk, xs, ys in ent_series:
            if not xs:
                continue
            all_ent.extend(ys)
            (line_e,) = ax_ent.plot(
                xs,
                ys,
                color=col,
                linestyle="--",
                marker=mrk,
                linewidth=1.5,
                markersize=4.8,
                alpha=0.72,
                label=f"{lbl} (|dEnt|)",
                zorder=3,
            )
            handles.append(line_e)

        bound_line = ax_ent.axhline(
            max_ent,
            color=_OI_DARK,
            linestyle=":",
            linewidth=1.5,
            label=f"Fluency Safety Bound (|dEnt| <= {_fmt_num(max_ent, 2)})",
            zorder=2,
        )
        handles.append(bound_line)

        ax_l.axhline(0.0, color=_OI_SLATE, linewidth=0.85, alpha=0.8, zorder=1)
        ax_l.axvline(p_alpha, color=_OI_SLATE, linestyle="-.", linewidth=1.0, alpha=0.65, zorder=1)

        mf_lo = min(0.0, min(all_mf, default=0.0))
        mf_hi = max(0.5, max(all_mf, default=1.0))
        mf_sp = max(mf_hi - mf_lo, 0.5)
        ax_l.set_ylim(mf_lo - 0.14 * mf_sp, mf_hi + 0.18 * mf_sp)

        ent_hi = max(max_ent * 1.18, max(all_ent, default=max_ent) * 1.18)
        ax_ent.set_ylim(-0.05 * ent_hi, ent_hi)

        sorted_xs = sorted(all_xs)
        ax_l.set_xticks(sorted_xs)
        ax_l.set_xticklabels([_fmt_num(v, 1) for v in sorted_xs], fontsize=8.4)
        ax_l.set_xlabel("Steering Strength alpha", fontsize=9.6, fontweight="bold", labelpad=5)
        ax_l.set_ylabel("Mode A Margin-Flip (nats, solid)", fontsize=9.4, fontweight="bold", color=_OI_DARK)
        ax_ent.set_ylabel("Entropy Shift |dH| (nats, dashed)", fontsize=9.2, fontweight="bold", color="#475569")
        ax_l.set_title(
            "(A) Dose-Response Alpha Sweep & Fluency Safety Bound",
            fontsize=10.3,
            fontweight="bold",
            pad=9,
            color=_OI_DARK,
        )
        ax_l.grid(True, linestyle="--", alpha=0.30, zorder=0)
        ax_l.spines["top"].set_visible(False)
        ax_ent.spines["top"].set_visible(False)
        ax_l.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            fontsize=7.1,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    # ---- Right panel (B): Base Native Readout vs Steering Gain Stratification ----
    per_shard = [_as_map(r) for r in _as_list(strat.get("per_shard")) if _as_map(r)]
    thr = _to_float(strat.get("threshold"), _to_float(cfg.get("high_base_readout_threshold"), 0.5)) or 0.5
    hi_str = _as_map(strat.get("high_base_readout"))
    lo_str = _as_map(strat.get("low_base_readout"))
    corrs = _as_map(strat.get("correlations"))

    if not per_shard:
        _draw_placeholder(
            ax_r,
            "(B) Base Readout Stratification (Pre-Intervention Acc vs Gain)",
            "No readout_stratification['per_shard'] entries in summary.json",
        )
    else:
        bodies_present = sorted({str(r.get("target_body_id") or "unknown") for r in per_shard})
        body_colors = {
            bid: _SERIES_COLORS[i % len(_SERIES_COLORS)] for i, bid in enumerate(bodies_present)
        }
        body_markers = ("o", "s", "^", "D", "P", "X")

        all_y_sc: list[float] = []
        for b_idx, bid in enumerate(bodies_present):
            b_rows = [r for r in per_shard if str(r.get("target_body_id") or "unknown") == bid]
            xs_b = [_to_float(r.get("base_native_acc")) for r in b_rows]
            ys_b = [_to_float(r.get("mode_a_xarch_margin_flip")) for r in b_rows]
            pts_b = [(x, y) for x, y in zip(xs_b, ys_b) if x is not None and y is not None]
            if not pts_b:
                continue
            all_y_sc.extend(p[1] for p in pts_b)
            ax_r.scatter(
                [p[0] for p in pts_b],
                [p[1] for p in pts_b],
                color=body_colors[bid],
                marker=body_markers[b_idx % len(body_markers)],
                s=64,
                alpha=0.88,
                edgecolor="#0f172a",
                linewidth=0.65,
                label=_short_label(bid, 18),
                zorder=4,
            )

        ax_r.axvline(
            thr,
            color=_OI_VERMILION,
            linestyle="--",
            linewidth=1.4,
            label=f"Readout Split ({_fmt_num(thr, 2)})",
            zorder=3,
        )
        ax_r.axhline(0.0, color=_OI_SLATE, linewidth=0.85, alpha=0.8, zorder=2)

        c_xa = _as_map(corrs.get("base_acc_vs_mode_a_xarch_margin_flip"))
        c_mb = _as_map(corrs.get("base_acc_vs_mode_b_xarch_acc_gain"))
        n_hi = _to_int(hi_str.get("n_shards"), 0) or 0
        n_lo = _to_int(lo_str.get("n_shards"), 0) or 0
        box_lines = [
            f"Corr (XArch Mode A MF): r={_fmt_num(c_xa.get('pearson'), 3)}, rho={_fmt_num(c_xa.get('spearman'), 3)}",
            f"Corr (XArch Mode B dAcc): r={_fmt_num(c_mb.get('pearson'), 3)}, rho={_fmt_num(c_mb.get('spearman'), 3)}",
            f"High (>={_fmt_num(thr, 2)}, n={n_hi}): A_mf={_fmt_num(hi_str.get('mode_a_xarch_margin_flip'), 2, signed=True)}, B_dAcc={_fmt_num(hi_str.get('mode_b_xarch_acc_gain'), 3, signed=True)}",
            f"Low  (<{_fmt_num(thr, 2)}, n={n_lo}): A_mf={_fmt_num(lo_str.get('mode_a_xarch_margin_flip'), 2, signed=True)}, B_dAcc={_fmt_num(lo_str.get('mode_b_xarch_acc_gain'), 3, signed=True)}",
        ]
        ax_r.text(
            0.02,
            0.97,
            _clean_text_zero("\n".join(box_lines)),
            transform=ax_r.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            color=_OI_DARK,
            family="monospace",
            bbox={
                "boxstyle": "round,pad=0.38",
                "facecolor": "#f8fafc",
                "edgecolor": _OI_SLATE,
                "linewidth": 0.9,
                "alpha": 0.95,
            },
            zorder=7,
        )

        y_lo = min(0.0, min(all_y_sc, default=0.0))
        y_hi = max(0.5, max(all_y_sc, default=1.0))
        y_sp = max(y_hi - y_lo, 0.5)
        ax_r.set_xlim(-0.04, 1.06)
        ax_r.set_ylim(y_lo - 0.12 * y_sp, y_hi + 0.36 * y_sp)
        ax_r.set_xlabel("Pre-Intervention Base Native Accuracy", fontsize=9.6, fontweight="bold", labelpad=5)
        ax_r.set_ylabel("Mode A Cross-Arch Margin-Flip (nats)", fontsize=9.4, fontweight="bold", labelpad=5)
        ax_r.set_title(
            "(B) Base Readout Stratification vs Steering Gain",
            fontsize=10.3,
            fontweight="bold",
            pad=9,
            color=_OI_DARK,
        )
        ax_r.grid(True, linestyle="--", alpha=0.30, zorder=0)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=min(len(bodies_present) + 1, 3),
            fontsize=7.4,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
        )

    gate_str = f"{verdict} ({n_pass}/{n_tot})" if n_tot > 0 else verdict
    fig.suptitle(
        _clean_text_zero(
            f"exp17d Dose-Response Alpha Sweep & Base-Readout Stratification  |  Verdict: {gate_str}"
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.95,
        color=_OI_DARK,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Bidirectional Parity, Hook Fidelity Telemetry & E17D-G1..G5 Gates
# ---------------------------------------------------------------------------


def plot_exp17d_hygiene_and_gates(
    summary: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot bidirectional parity + hygiene telemetry (left) and E17D-G1..G5 scorecard (right)."""
    out = _ensure_parent(output_path)
    mode_a_grp = _as_map(summary.get("mode_a_by_group"))
    hyg = _as_map(summary.get("hygiene"))
    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)

    fig = plt.figure(figsize=(17.6, 8.0), dpi=300)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.18)
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.22, 0.95], hspace=0.58
    )
    ax_dir = fig.add_subplot(gs_left[0])
    ax_hyg = fig.add_subplot(gs_left[1])
    ax_gate = fig.add_subplot(outer[1])
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.06, right=0.98)

    # ---- Top-left (A1): Bidirectional cross-family steering parity ----
    dir_keys = _discover_cross_family_directions(mode_a_grp)
    if not dir_keys and "cross_family" in mode_a_grp:
        dir_keys = ["cross_family"]

    if not dir_keys:
        _draw_placeholder(
            ax_dir,
            "(A) Bidirectional Cross-Family Steering Parity",
            "No cross-family direction groups available in mode_a_by_group",
        )
    else:
        xd = np.arange(len(dir_keys), dtype=np.float64)
        cond_bars = [
            ("X-Arch Transfer", "cross_arch_transfer", _OI_BLUE),
            ("Unaligned Donor", "unaligned_donor", _OI_ORANGE),
            ("Shuffled Gauge", "shuffled_gauge_null", _OI_PURPLE),
            ("Rewired Null", "rewired_action_null", _OI_VERMILION),
        ]
        bw = 0.19
        all_v: list[float] = []
        for c_idx, (clbl, ckey, col) in enumerate(cond_bars):
            off = (c_idx - 1.5) * bw
            raw_vs = [_nested_float(mode_a_grp, dk, ckey, "margin_flip") for dk in dir_keys]
            all_v.extend(v for v in raw_vs if v is not None)
            bars = ax_dir.bar(
                xd + off,
                [v if v is not None else 0.0 for v in raw_vs],
                width=bw,
                color=col,
                edgecolor="#0f172a",
                linewidth=0.5,
                label=clbl,
                zorder=3,
            )
            y_ref_span = max(max(all_v, default=1.0) - min(0.0, min(all_v, default=0.0)), 0.5)
            for bar, rv in zip(bars, raw_vs):
                if rv is None:
                    continue
                is_neg = rv < 0.0
                pad = -0.045 * y_ref_span if is_neg else 0.032 * y_ref_span
                ax_dir.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rv + pad,
                    _fmt_num(rv, 2, signed=True),
                    ha="center",
                    va="top" if is_neg else "bottom",
                    fontsize=6.6,
                    fontweight="bold" if c_idx == 0 else "normal",
                    color=_OI_DARK,
                    zorder=7,
                )

        y_lo = min(0.0, min(all_v, default=0.0))
        y_hi = max(0.5, max(all_v, default=1.0))
        y_sp = max(y_hi - y_lo, 0.5)
        ax_dir.axhline(0.0, color=_OI_SLATE, linewidth=0.9, zorder=2)
        ax_dir.set_ylim(y_lo - (0.24 * y_sp if y_lo < 0.0 else 0.06), y_hi + 0.30 * y_sp)
        ax_dir.set_xticks(xd)
        ax_dir.set_xticklabels(
            [dk.replace("_to_", " -> ") for dk in dir_keys],
            fontsize=8.2,
            fontweight="bold",
        )
        ax_dir.set_ylabel("Mode A Margin-Flip (nats)", fontsize=9.0, fontweight="bold")
        ax_dir.set_title(
            "(A) Bidirectional Cross-Family Steering Parity vs Nulls",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        ax_dir.grid(True, axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax_dir.spines["top"].set_visible(False)
        ax_dir.spines["right"].set_visible(False)
        ax_dir.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            fontsize=7.3,
            frameon=True,
            facecolor="white",
        )

    # ---- Bottom-left (A2): Hook Fidelity & Hygiene Telemetry Card ----
    ax_hyg.set_xlim(0.0, 1.0)
    ax_hyg.set_ylim(0.0, 1.0)
    ax_hyg.axis("off")
    if not hyg:
        _draw_placeholder(
            ax_hyg,
            "(B) Hook Fidelity & Leakage Hygiene Telemetry",
            "No hygiene telemetry found in summary.json",
        )
    else:
        ax_hyg.set_title(
            "(B) Hook Fidelity & Leakage Hygiene Telemetry",
            fontsize=10.1,
            fontweight="bold",
            pad=6,
            color=_OI_DARK,
        )
        card_bg = mpatches.FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.94,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=1.0,
        )
        ax_hyg.add_patch(card_bg)

        rows_left = [
            ("Max Hook Logit Diff", f"{_fmt_sci_or_num(hyg.get('max_hook_logit_abs_diff'), 4)} (tol {_fmt_sci_or_num(hyg.get('hook_logit_diff_tolerance'), 4)})"),
            ("Min Shard Cosine", _fmt_num(hyg.get("min_shard_cosine"), 5)),
            ("Fallback Hook Shards", _fmt(hyg.get("used_fallback_hook_count"))),
            ("Low-Precision Dtype", _fmt(hyg.get("any_low_precision_dtype"))),
            ("All Metrics Finite", _fmt(hyg.get("all_metrics_finite"))),
        ]
        rows_right = [
            ("Max Group Overlap", _fmt_num(hyg.get("max_group_overlap_ratio"), 4)),
            ("Min s2s Edge Cov", _fmt_num(hyg.get("min_train_edge_coverage_s2s"), 4)),
            ("Bodies / Shards", f"{_fmt(hyg.get('n_bodies'))} / {_fmt(hyg.get('n_shards'))}"),
            ("s2s Edges (Flip)", f"{_fmt(hyg.get('total_s2s_edges'))} ({_fmt(hyg.get('total_s2s_flip_edges'))})"),
            ("2-Step NR Paths", _fmt(hyg.get("total_two_step_paths"))),
        ]
        ys = np.linspace(0.84, 0.16, 5)
        for y_pos, (k1, v1), (k2, v2) in zip(ys, rows_left, rows_right):
            ax_hyg.text(0.04, y_pos, f"{k1}:", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#334155")
            ax_hyg.text(0.28, y_pos, _clean_text_zero(str(v1)), ha="left", va="center", fontsize=7.5, family="monospace", color=_OI_DARK)
            ax_hyg.text(0.56, y_pos, f"{k2}:", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#334155")
            ax_hyg.text(0.79, y_pos, _clean_text_zero(str(v2)), ha="left", va="center", fontsize=7.5, family="monospace", color=_OI_DARK)

    # ---- Right panel (C): Pre-Registered E17D-G1..G5 Gate Scorecard ----
    ax_gate.set_xlim(0.0, 1.0)
    ax_gate.set_ylim(0.0, 1.0)
    ax_gate.axis("off")

    if not gates_map:
        _draw_placeholder(
            ax_gate,
            "(C) Pre-Registered Gate Scorecard (E17D-G1..G5)",
            "No gates evaluation payload found in summary.json",
        )
    else:
        ax_gate.set_title(
            "(C) Pre-Registered Gate Scorecard (E17D-G1..G5)",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
            color=_OI_DARK,
        )
        v_col = _verdict_color(verdict)
        banner = mpatches.FancyBboxPatch(
            (0.01, 0.885),
            0.98,
            0.095,
            boxstyle="round,pad=0.008,rounding_size=0.016",
            facecolor=v_col,
            edgecolor="none",
        )
        ax_gate.add_patch(banner)
        ax_gate.text(
            0.50,
            0.933,
            f"VERDICT: {verdict}   |   Passed: {n_pass}/{n_tot}   (Scientific G2..G5: {n_sci}/4)",
            ha="center",
            va="center",
            fontsize=9.1,
            fontweight="bold",
            color="white",
        )

        gate_keys = sorted(gates_map.keys())
        n_g = len(gate_keys)
        avail_h = 0.84
        gap = 0.018
        row_h = min(0.155, (avail_h - gap * max(n_g - 1, 0)) / max(n_g, 1))
        y_top_start = 0.855

        for idx, gk in enumerate(gate_keys):
            ge = _as_map(gates_map[gk])
            passed = ge.get("passed")
            n_chk_ok, n_chk_tot, failed_chks = _gate_checks_summary(ge)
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
            ax_gate.add_patch(card)

            badge = mpatches.FancyBboxPatch(
                (0.024, y_bot + row_h * 0.27),
                0.086,
                row_h * 0.46,
                boxstyle="round,pad=0.004,rounding_size=0.010",
                facecolor=b_bg,
                edgecolor="none",
            )
            ax_gate.add_patch(badge)
            ax_gate.text(
                0.067,
                y_bot + row_h * 0.50,
                b_txt,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="white",
            )

            ax_gate.text(
                0.128,
                y_bot + row_h * 0.78,
                str(gk),
                ha="left",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=_OI_DARK,
            )
            gname = str(ge.get("name") or "")
            ax_gate.text(
                0.245,
                y_bot + row_h * 0.78,
                gname,
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="#334155",
            )
            ax_gate.text(
                0.975,
                y_bot + row_h * 0.78,
                f"{n_chk_ok}/{n_chk_tot} checks",
                ha="right",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=ec,
            )

            obs_str = _clean_text_zero(_gate_observed_summary(gk, summary))
            ax_gate.text(
                0.128,
                y_bot + row_h * 0.46,
                obs_str,
                ha="left",
                va="center",
                fontsize=6.3,
                family="monospace",
                color=_OI_DARK,
            )

            if failed_chks:
                fail_str = "Failed: " + ", ".join(failed_chks[:3]) + (
                    f" (+{len(failed_chks) - 3})" if len(failed_chks) > 3 else ""
                )
                ax_gate.text(
                    0.128,
                    y_bot + row_h * 0.16,
                    fail_str,
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color=_OI_VERMILION,
                    fontweight="bold",
                )
            else:
                ax_gate.text(
                    0.128,
                    y_bot + row_h * 0.16,
                    "All pre-registered sub-checks satisfied." if n_chk_tot > 0 else "No sub-checks recorded.",
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color="#475569",
                )

    fig.suptitle(
        _clean_text_zero(
            f"exp17d Cross-Family Parity, Hook Fidelity & Pre-Registered Gate Evaluation  |  Verdict: {verdict} ({n_pass}/{n_tot})"
        ),
        fontsize=12.2,
        fontweight="bold",
        y=0.96,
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
    hyg = _as_map(summary.get("hygiene"))
    mode_a = _as_map(summary.get("mode_a"))
    mode_b = _as_map(summary.get("mode_b"))
    strat = _as_map(summary.get("readout_stratification"))

    if bool(summary.get("mock_models")):
        caveats.append(
            (
                "Mock-Model Run",
                "This summary was generated with <code>mock_models=True</code> (pure-NumPy synthetic linear readout heads). "
                "Use for pipeline verification only; real scientific claims require real-LLM Colab GPU runs.",
            )
        )

    fb_cnt = _to_int(hyg.get("used_fallback_hook_count"), 0) or 0
    if fb_cnt > 0:
        caveats.append(
            (
                "Full-Model Pre-Hook Fallback Active",
                f"{fb_cnt} shard(s) used the full-model forward pre-hook fallback rather than accelerated tail-forward.",
            )
        )

    failed_gates = [
        gk for gk in sorted(gates_map.keys()) if _as_map(gates_map[gk]).get("passed") is False
    ]
    if failed_gates:
        for gk in failed_gates:
            ge = _as_map(gates_map[gk])
            n_ok, n_all, fails = _gate_checks_summary(ge)
            caveats.append(
                (
                    f"Gate {gk} FAIL ({ge.get('name', 'unnamed')}, {n_ok}/{n_all} checks)",
                    f"Observed: <code>{html.escape(_gate_observed_summary(gk, summary))}</code>. "
                    f"Failed checks: <code>{html.escape(', '.join(fails) or 'none')}</code>.",
                )
            )
    elif n_tot > 0:
        caveats.append(
            (
                f"Gate Verdict: {verdict} ({n_pass}/{n_tot}, scientific G2..G5: {n_sci}/4)",
                "All recorded pre-registered gates passed in this summary.json.",
            )
        )

    # Dynamic Formula B1 vs B2 comparison diagnostic
    b1_s = _nested_float(mode_b, "stalk_only_self", "target_cand_acc")
    b2_s = _nested_float(mode_b, "self_sheaf_repair", "target_cand_acc")
    ms_acc = _nested_float(mode_b, "mean_shift_only", "target_cand_acc")
    if b1_s is not None or b2_s is not None:
        caveats.append(
            (
                "Mode B Formula B1 (Stalk-Only) vs Formula B2 (Offset Removal + Stalk)",
                f"<code>stalk_only_self</code>={_fmt_num(b1_s, 4)}, "
                f"<code>mean_shift_only</code>={_fmt_num(ms_acc, 4)}, "
                f"<code>self_sheaf_repair</code> (B2)={_fmt_num(b2_s, 4)}.",
            )
        )

    # Dynamic Readout Stratification diagnostic
    hi_str = _as_map(strat.get("high_base_readout"))
    lo_str = _as_map(strat.get("low_base_readout"))
    if hi_str or lo_str:
        thr = _to_float(strat.get("threshold"), 0.5)
        caveats.append(
            (
                f"Pre-Intervention Readout Stratification (threshold={_fmt_num(thr, 2)})",
                f"High stratum (n={_fmt(hi_str.get('n_shards'))}): Mode A X-Arch MF={_fmt_num(hi_str.get('mode_a_xarch_margin_flip'), 3, signed=True)}, "
                f"Mode B X-Arch dAcc={_fmt_num(hi_str.get('mode_b_xarch_acc_gain'), 3, signed=True)} | "
                f"Low stratum (n={_fmt(lo_str.get('n_shards'))}): Mode A X-Arch MF={_fmt_num(lo_str.get('mode_a_xarch_margin_flip'), 3, signed=True)}, "
                f"Mode B X-Arch dAcc={_fmt_num(lo_str.get('mode_b_xarch_acc_gain'), 3, signed=True)}.",
            )
        )

    # Subspace-only oracle vs full-ambient oracle reminder
    orc_sub = _nested_float(mode_a, "oracle_subspace_k8", "margin_flip")
    orc_full = _nested_float(mode_a, "oracle_full", "margin_flip")
    if orc_sub is not None or orc_full is not None:
        caveats.append(
            (
                "Subspace Ceiling vs Full-Ambient Oracle",
                f"Mode A <code>oracle_subspace_k8</code> margin_flip={_fmt_num(orc_sub, 3, signed=True)} "
                f"vs <code>oracle_full</code>={_fmt_num(orc_full, 3, signed=True)} "
                "(all sheaf operators perturb strictly inside the train-fit stalk subspace).",
            )
        )

    return caveats


def _render_condition_table_rows(
    section: Mapping[str, Any],
    preferred_order: Sequence[str],
) -> str:
    keys = [k for k in preferred_order if k in section]
    extras = sorted(k for k in section.keys() if k not in keys)
    rows: list[str] = []
    for cond in keys + extras:
        m = _as_map(section.get(cond))
        if not m:
            continue
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(cond))}</code></td>"
            f"<td>{_fmt_num(m.get('margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(m.get('flip_target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(m.get('target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(m.get('target_logprob_gain'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(m.get('entropy_shift_abs'), 4)}</td>"
            f"<td>{_fmt_num(m.get('mean_cand_kl_vs_base'), 4)}</td>"
            "</tr>"
        )
    return "".join(rows)


def render_exp17d_sheaf_steer_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, str | Path],
    output_path: str | Path,
) -> Path:
    """Render standalone base64-embedded HTML report strictly from ``summary.json``."""
    out = _ensure_parent(output_path)
    cfg = _as_map(summary.get("config"))
    hyg = _as_map(summary.get("hygiene"))
    body_families = _as_map(summary.get("body_families"))
    mode_a = _as_map(summary.get("mode_a"))
    mode_a_grp = _as_map(summary.get("mode_a_by_group"))
    cf_sec = _as_map(mode_a_grp.get("cross_family")) or mode_a
    mode_a_pair = _as_map(summary.get("mode_a_by_pair"))
    mode_a2s = _as_map(summary.get("mode_a2s"))
    mode_b = _as_map(summary.get("mode_b"))
    mode_b_pair = _as_map(summary.get("mode_b_by_pair"))
    mode_a_alg = _as_map(summary.get("mode_a_by_algebra"))
    mode_a2s_alg = _as_map(summary.get("mode_a2s_by_algebra"))
    mode_b_alg = _as_map(summary.get("mode_b_by_algebra"))
    strat = _as_map(summary.get("readout_stratification"))
    s1_meta = _as_map(summary.get("stage1_manifest_summary"))
    gates_map, verdict, n_pass, n_tot, n_sci = _get_gate_bundle(summary)

    # KPI cards
    kpi_cards = [
        (
            "Pre-Registered Verdict",
            _verdict_badge_html(verdict),
            f"{n_pass}/{n_tot} gates passed (scientific G2..G5: {n_sci}/4)",
        ),
        (
            "Mode A: Cross-Arch Steering",
            _fmt_num(_nested_float(cf_sec, "cross_arch_transfer", "margin_flip"), 3, signed=True),
            f"Flip Acc {_fmt_num(_nested_float(cf_sec, 'cross_arch_transfer', 'flip_target_cand_acc'), 3)} | "
            f"Self MF {_fmt_num(_nested_float(mode_a, 'self_sheaf', 'margin_flip'), 3, signed=True)}",
        ),
        (
            "Mode A 2-Step Bonus",
            _fmt_num(_nested_float(mode_a2s, "cross_arch_transfer_2step", "margin_flip"), 3, signed=True),
            f"Self 2s {_fmt_num(_nested_float(mode_a2s, 'self_2step', 'margin_flip'), 3, signed=True)} | "
            f"Rew 2s {_fmt_num(_nested_float(mode_a2s, 'rewired_action_null_2step', 'margin_flip'), 3, signed=True)}",
        ),
        (
            "Mode B: Live Action Repair",
            _fmt_num(_nested_float(mode_b, "cross_arch_transfer_repair", "target_cand_acc"), 4),
            f"Base {_fmt_num(_nested_float(mode_b, 'no_intervention', 'target_cand_acc'), 3)} | "
            f"MShift {_fmt_num(_nested_float(mode_b, 'mean_shift_only', 'target_cand_acc'), 3)} | "
            f"LPG {_fmt_num(_nested_float(mode_b, 'cross_arch_transfer_repair', 'target_logprob_gain'), 3, signed=True)}",
        ),
        (
            "Hook Fidelity & Hygiene",
            f"{_fmt_sci_or_num(hyg.get('max_hook_logit_abs_diff'), 3)} / {_fmt_num(hyg.get('min_shard_cosine'), 4)}",
            f"hdiff / min_cos | ov={_fmt_num(hyg.get('max_group_overlap_ratio'), 2)} | cov={_fmt_num(hyg.get('min_train_edge_coverage_s2s'), 2)}",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi-card"><div class="kpi-lbl">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{html.escape(_clean_text_zero(sub))}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    # Gate rows
    gate_rows: list[str] = []
    for gk in sorted(gates_map.keys()):
        ge = _as_map(gates_map[gk])
        n_ok, n_all, fails = _gate_checks_summary(ge)
        fail_txt = "All passed" if not fails else ", ".join(fails)
        gate_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(gk))}</strong></td>"
            f"<td>{html.escape(str(ge.get('name') or 'N/A'))}</td>"
            f"<td>{_badge_html(ge.get('passed'))}</td>"
            f"<td>{n_ok}/{n_all}</td>"
            f"<td><code>{html.escape(_gate_observed_summary(gk, summary))}</code></td>"
            f"<td><code>{html.escape(fail_txt)}</code></td>"
            "</tr>"
        )

    # Stage 1 body telemetry rows
    body_ids = [str(b) for b in _as_list(summary.get("body_ids"))]
    s1_models = {str(_as_map(m).get("body_id")): _as_map(m) for m in _as_list(s1_meta.get("models")) if _as_map(m)}
    if not body_ids and s1_models:
        body_ids = sorted(s1_models.keys())
    model_rows: list[str] = []
    for bid in body_ids:
        mm = _as_map(s1_models.get(bid))
        model_rows.append(
            "<tr>"
            f"<td><code>{html.escape(bid)}</code></td>"
            f"<td>{html.escape(str(mm.get('family') or body_families.get(bid) or 'N/A'))}</td>"
            f"<td><code>{html.escape(str(mm.get('hf_model_id') or 'N/A'))}</code></td>"
            f"<td>{html.escape(str(mm.get('dtype_used') or 'N/A'))}</td>"
            f"<td>{_fmt_sci_or_num(mm.get('max_hook_logit_abs_diff'), 4)}</td>"
            f"<td>{_fmt_num(mm.get('min_shard_cosine'), 5)}</td>"
            f"<td>{_fmt(mm.get('used_fallback_hook'))}</td>"
            f"<td>{_fmt_num(mm.get('elapsed_sec'), 2)}</td>"
            "</tr>"
        )

    # Mode A / 2-step / Mode B tables
    mode_a_rows = _render_condition_table_rows(
        mode_a,
        (
            "oracle_full",
            "oracle_subspace_k8",
            "oracle_subspace_k16",
            "self_sheaf",
            "self_sheaf_k16",
            "cross_arch_transfer",
            "cross_arch_transfer_k16",
            "unaligned_donor",
            "shuffled_gauge_null",
            "rewired_action_null",
            "layer0_donor_transfer",
            "norm_matched_random",
            "no_intervention",
        ),
    )
    mode_a2s_rows = _render_condition_table_rows(
        mode_a2s,
        (
            "oracle_full",
            "oracle_subspace_k8",
            "self_2step",
            "cross_arch_transfer_2step",
            "shuffled_gauge_null_2step",
            "rewired_action_null_2step",
            "norm_matched_random_2step",
            "no_intervention",
        ),
    )
    mode_b_rows = _render_condition_table_rows(
        mode_b,
        (
            "oracle_full_repair",
            "oracle_subspace_repair",
            "self_sheaf_repair",
            "cross_arch_transfer_repair",
            "mean_shift_only",
            "stalk_only_self",
            "stalk_only_transfer",
            "rewired_action_null_repair",
            "shuffled_gauge_null_repair",
            "norm_matched_random_repair",
            "no_intervention",
        ),
    )

    # Directed pair table
    all_pairs = sorted(set(mode_a_pair.keys()) | set(mode_b_pair.keys()))
    pair_rows: list[str] = []
    for pkey in all_pairs:
        ptype, dlabel = _pair_direction_info(str(pkey), body_families)
        pa = _as_map(mode_a_pair.get(pkey))
        pb = _as_map(mode_b_pair.get(pkey))
        pair_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(pkey))}</code></td>"
            f"<td>{html.escape(ptype)}</td>"
            f"<td><code>{html.escape(dlabel)}</code></td>"
            f"<td>{_fmt_num(_nested_float(pa, 'cross_arch_transfer', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(pa, 'cross_arch_transfer', 'flip_target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(pa, 'rewired_action_null', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(pa, 'shuffled_gauge_null', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(pb, 'cross_arch_transfer_repair', 'target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(pb, 'cross_arch_transfer_repair', 'target_logprob_gain'), 4, signed=True)}</td>"
            "</tr>"
        )

    # Readout stratification tables
    hi_str = _as_map(strat.get("high_base_readout"))
    lo_str = _as_map(strat.get("low_base_readout"))
    corrs = _as_map(strat.get("correlations"))
    stratum_rows: list[str] = []
    for slbl, smap in (("High Base Readout", hi_str), ("Low Base Readout", lo_str)):
        if not smap:
            continue
        stratum_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(slbl)}</strong></td>"
            f"<td>{_fmt(smap.get('n_shards'))}</td>"
            f"<td>{_fmt_num(smap.get('mean_base_native_acc'), 4)}</td>"
            f"<td>{_fmt_num(smap.get('mode_a_self_margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(smap.get('mode_a_xarch_margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(smap.get('mode_a_xarch_flip_acc'), 4)}</td>"
            f"<td>{_fmt_num(smap.get('mode_b_self_acc_gain'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(smap.get('mode_b_xarch_acc_gain'), 4, signed=True)}</td>"
            "</tr>"
        )

    corr_rows: list[str] = []
    for ck in sorted(corrs.keys()):
        cm = _as_map(corrs[ck])
        corr_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(ck))}</code></td>"
            f"<td>{_fmt(cm.get('n'))}</td>"
            f"<td>{_fmt_num(cm.get('pearson'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(cm.get('spearman'), 4, signed=True)}</td>"
            "</tr>"
        )

    # Algebraic stratification table
    alg_rows: list[str] = []
    for akey in sorted(set(mode_a_alg.keys()) | set(mode_b_alg.keys())):
        aa = _as_map(mode_a_alg.get(akey))
        a2 = _as_map(mode_a2s_alg.get(akey))
        ab = _as_map(mode_b_alg.get(akey))
        alg_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(akey))}</strong></td>"
            f"<td>{_fmt_num(_nested_float(aa, 'self_sheaf', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(aa, 'cross_arch_transfer', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(a2, 'cross_arch_transfer_2step', 'margin_flip'), 4, signed=True)}</td>"
            f"<td>{_fmt_num(_nested_float(ab, 'no_intervention', 'target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(ab, 'self_sheaf_repair', 'target_cand_acc'), 4)}</td>"
            f"<td>{_fmt_num(_nested_float(ab, 'cross_arch_transfer_repair', 'target_cand_acc'), 4)}</td>"
            "</tr>"
        )

    caveats = _build_dynamic_caveats(summary)
    caveats_lis = "".join(
        f"<li><strong>{html.escape(h)}:</strong> {body}</li>" for h, body in caveats
    )

    fig_specs = [
        ("01_mode_a_causal_steering", "Figure 1 — Mode A Causal State Steering (1-Step, Directed Pairs & 2-Step Bonus)"),
        ("02_mode_b_live_repair", "Figure 2 — Mode B Live Action-Prompt Repair & Per-Body / Algebra Breakdown"),
        ("03_alpha_sweep_and_readout_stratification", "Figure 3 — Dose-Response Alpha Sweep & Base-Readout Stratification"),
        ("04_hygiene_and_gates", "Figure 4 — Cross-Family Parity, Hook Fidelity Telemetry & Pre-Registered E17D-G1..G5 Gates"),
    ]
    fig_blocks: list[str] = []
    for key, caption in fig_specs:
        raw_p = figure_paths.get(key)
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
    sig_short = html.escape(str(s1_meta.get("config_signature") or "N/A")[:16])
    runtime_s = _fmt_num(summary.get("runtime_sec"), 2)
    k_main = _fmt(cfg.get("stalk_dim"))
    k_alt = _fmt(cfg.get("alt_stalk_dim"))
    p_alpha = _fmt_num(cfg.get("primary_alpha"), 2)
    _ = _fmt_pm

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project Ghost — exp17d Active Cross-Architecture Sheaf Steering Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; line-height: 1.48; }}
  .wrap {{ max-width: 1500px; margin: 0 auto; padding: 24px; }}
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
    <h1>Project Ghost — exp17d Active Cross-Architecture Orthogonal Sheaf Steering Report</h1>
    <div class="meta">Schema: {schema_ver} | Analysis: {ana_ver} | Mode: {mode_str} | Stalk k={k_main}/{k_alt} | Primary alpha={p_alpha} | Stage 1 Sig: {sig_short} | Runtime: {runtime_s} s</div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Pre-Registered Gate Summary (E17D-G1..G5)</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Gate</th><th>Name</th><th>Status</th><th>Checks</th><th>Observed</th><th>Failed Checks</th></tr></thead>
      <tbody>{"".join(gate_rows) or '<tr><td colspan="6">No gate evaluation payload present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card warn-card">
    <h2>Honest Diagnostics &amp; Caveats</h2>
    <ul class="findings">{caveats_lis}</ul>
  </section>

  {"".join(fig_blocks)}

  <section class="card">
    <h2>Hook Fidelity, Leakage Hygiene &amp; Stage 1 Body Telemetry</h2>
    <div class="sub-meta">Scenarios covered: {_fmt(hyg.get('n_scenarios_covered'))} | Shards: {_fmt(hyg.get('n_shards'))} | s2s edges: {_fmt(hyg.get('total_s2s_edges'))} (flip: {_fmt(hyg.get('total_s2s_flip_edges'))}) | 2-step NR paths: {_fmt(hyg.get('total_two_step_paths'))}</div>
    <div class="table-wrap"><table>
      <thead><tr><th>Body ID</th><th>Family</th><th>Model ID</th><th>Dtype</th><th>Max Hook Diff</th><th>Min Shard Cos</th><th>Fallback Hook</th><th>Elapsed (s)</th></tr></thead>
      <tbody>{"".join(model_rows) or '<tr><td colspan="8">No Stage 1 body telemetry present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Mode A — 1-Step Causal State Steering &amp; 2-Step Compositional Bonus</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Mode A 1-Step Condition</th><th>Margin-Flip</th><th>Flip Target Acc</th><th>Target Cand Acc</th><th>LogProb Gain</th><th>|dEntropy|</th><th>Cand KL</th></tr></thead>
      <tbody>{mode_a_rows or '<tr><td colspan="7">No Mode A 1-step metrics present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Mode A 2-Step Condition</th><th>Margin-Flip</th><th>Flip Target Acc</th><th>Target Cand Acc</th><th>LogProb Gain</th><th>|dEntropy|</th><th>Cand KL</th></tr></thead>
      <tbody>{mode_a2s_rows or '<tr><td colspan="7">No Mode A 2-step metrics present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Mode B — Live Action-Prompt Repair</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Mode B Condition</th><th>Margin-Flip</th><th>Flip Target Acc</th><th>Target Cand Acc</th><th>LogProb Gain</th><th>|dEntropy|</th><th>Cand KL</th></tr></thead>
      <tbody>{mode_b_rows or '<tr><td colspan="7">No Mode B metrics present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Directed Pair Steering Breakdown &amp; Algebraic Stratification</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Directed Pair</th><th>Pair Type</th><th>Direction</th><th>Mode A X-Arch MF</th><th>Mode A X-Arch Flip Acc</th><th>Mode A Rew Null MF</th><th>Mode A Shuf Gauge MF</th><th>Mode B X-Arch Acc</th><th>Mode B X-Arch LPG</th></tr></thead>
      <tbody>{"".join(pair_rows) or '<tr><td colspan="9">No directed pair metrics present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Algebra Class</th><th>Mode A Self MF</th><th>Mode A X-Arch MF</th><th>Mode A 2s X-Arch MF</th><th>Mode B Base Acc</th><th>Mode B Self Acc</th><th>Mode B X-Arch Acc</th></tr></thead>
      <tbody>{"".join(alg_rows) or '<tr><td colspan="7">No algebraic stratification metrics present.</td></tr>'}</tbody>
    </table></div>
  </section>

  <section class="card">
    <h2>Base-Readout Stratification (Threshold = {_fmt_num(strat.get('threshold'), 2)})</h2>
    <div class="table-wrap" style="margin-bottom:14px;"><table>
      <thead><tr><th>Stratum</th><th>n Shards</th><th>Mean Base Acc</th><th>Mode A Self MF</th><th>Mode A X-Arch MF</th><th>Mode A X-Arch Flip Acc</th><th>Mode B Self dAcc</th><th>Mode B X-Arch dAcc</th></tr></thead>
      <tbody>{"".join(stratum_rows) or '<tr><td colspan="8">No readout stratification strata present.</td></tr>'}</tbody>
    </table></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Correlation Pair</th><th>n</th><th>Pearson r</th><th>Spearman rho</th></tr></thead>
      <tbody>{"".join(corr_rows) or '<tr><td colspan="4">No readout correlations present.</td></tr>'}</tbody>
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


def render_all_exp17d_sheaf_steer_artifacts(
    summary: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Render all 4 PNG figures and standalone ``report.html`` from a summary dict or path."""
    if isinstance(summary, (str, Path)):
        s_path = Path(summary)
        if not s_path.is_file():
            raise FileNotFoundError(f"summary.json not found: {s_path}")
        summary_data = json.loads(s_path.read_text(encoding="utf-8"))
        if not isinstance(summary_data, Mapping):
            raise ValueError(
                f"summary.json root must be a JSON object, got {type(summary_data).__name__}."
            )
    elif isinstance(summary, Mapping):
        summary_data = summary
    else:
        raise ValueError(
            f"summary must be a Mapping or path to summary.json, got {type(summary).__name__}."
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    figure_paths: dict[str, Path] = {
        "01_mode_a_causal_steering": plot_exp17d_mode_a_causal_steering(
            summary_data, target_dir / "01_mode_a_causal_steering.png"
        ),
        "02_mode_b_live_repair": plot_exp17d_mode_b_live_repair(
            summary_data, target_dir / "02_mode_b_live_repair.png"
        ),
        "03_alpha_sweep_and_readout_stratification": plot_exp17d_alpha_sweep_and_readout_stratification(
            summary_data, target_dir / "03_alpha_sweep_and_readout_stratification.png"
        ),
        "04_hygiene_and_gates": plot_exp17d_hygiene_and_gates(
            summary_data, target_dir / "04_hygiene_and_gates.png"
        ),
    }
    report_path = render_exp17d_sheaf_steer_html_report(
        summary_data, figure_paths, target_dir / "report.html"
    )
    return {**figure_paths, "report_html": report_path}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 4 PNG figures and standalone report.html from exp17d summary.json (read-only)."
    )
    parser.add_argument(
        "--summary-json",
        "--summary",
        "--summary-path",
        dest="summary_json",
        type=Path,
        required=True,
        help="Path to existing exp17d summary.json (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Directory to write 4 PNGs and report.html.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Explicit read-only rendering flag (never modifies summary.json or steering shards).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for read-only exp17d Sheaf Steering visualization rendering."""
    args = _parse_cli_args(argv)
    rendered = render_all_exp17d_sheaf_steer_artifacts(args.summary_json, args.output_dir)
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}")
    return 0


__all__ = [
    "main",
    "plot_exp17d_alpha_sweep_and_readout_stratification",
    "plot_exp17d_hygiene_and_gates",
    "plot_exp17d_mode_a_causal_steering",
    "plot_exp17d_mode_b_live_repair",
    "render_all_exp17d_sheaf_steer_artifacts",
    "render_exp17d_sheaf_steer_html_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
