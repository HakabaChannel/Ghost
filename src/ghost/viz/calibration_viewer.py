"""Domain-agnostic calibration visualization & HTML report builder (M4.5, R4.5-3).

Forces the headless ``Agg`` backend so all plots render reliably in CI/WSL/headless
environments without an X server. Strictly domain-agnostic (no imports from
``ghost.worlds``).
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ghost.eval.pareto import ParetoSweepResult

_CURVE_STYLES: dict[str, dict[str, Any]] = {
    "mean_weight__mutual_min": {
        "label": "Soft Mean Weight (mutual_min)",
        "color": "#2563eb",
        "linestyle": "-",
        "marker": "o",
    },
    "mean_weight__union_mean": {
        "label": "Soft Mean Weight (union_mean)",
        "color": "#7c3aed",
        "linestyle": "-",
        "marker": "s",
    },
    "agreement_ratio__mutual_min": {
        "label": "Agreement Ratio (mutual_min)",
        "color": "#dc2626",
        "linestyle": "--",
        "marker": "^",
    },
    "agreement_ratio__union_mean": {
        "label": "Agreement Ratio (union_mean)",
        "color": "#d97706",
        "linestyle": "--",
        "marker": "D",
    },
}

_BODY_MARKERS = ("P", "X", "v", "h", "p")
_BODY_COLORS = ("#0f766e", "#be185d", "#4338ca", "#15803d", "#b45309")


def _short_body_name(body_id: str) -> str:
    return body_id.replace("body_", "")


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_consensus_pareto_pr_curve(
    sweep_results: Mapping[str, ParetoSweepResult],
    output_path: str | Path,
    *,
    hard_consensus_point: Mapping[str, float] | None = None,
    title: str = "Soft Consensus Precision-Recall Pareto Curves vs Single Bodies",
) -> Path:
    """Plot Precision-Recall curves for all soft consensus modes alongside single Bodies."""
    if not sweep_results:
        raise ValueError("sweep_results must be a non-empty mapping.")
    out = _ensure_parent(output_path)

    fig, ax = plt.subplots(figsize=(10.2, 6.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Background iso-F1 contours for direct visual Pareto reading.
    r_grid = np.linspace(0.01, 1.0, 200)
    for f1_level in (0.2, 0.4, 0.6, 0.8):
        denom = 2.0 * r_grid - f1_level
        valid = denom > 1e-6
        p_curve = np.where(valid, (f1_level * r_grid) / np.where(valid, denom, 1.0), np.nan)
        p_curve = np.where((p_curve >= 0.0) & (p_curve <= 1.0), p_curve, np.nan)
        ax.plot(r_grid, p_curve, color="#cbd5e1", linestyle=":", linewidth=0.9, zorder=1)
        idx_candidates = np.flatnonzero(np.isfinite(p_curve) & (r_grid >= 0.82))
        if idx_candidates.size > 0:
            idx = int(idx_candidates[0])
            ax.text(
                float(r_grid[idx]),
                float(p_curve[idx]) + 0.012,
                f"F1={f1_level:.1f}",
                fontsize=7.5,
                color="#64748b",
            )

    # Plot each soft-consensus PR curve and its best-F1 star.
    body_metrics_ref: Mapping[str, Mapping[str, float]] | None = None
    for key, res in sweep_results.items():
        if body_metrics_ref is None:
            body_metrics_ref = res.body_metrics
        style = _CURVE_STYLES.get(
            key,
            {
                "label": f"{res.mode} ({res.symmetrize})",
                "color": "#334155",
                "linestyle": "-",
                "marker": "o",
            },
        )
        # Filter to operating points with at least one predicted edge for clean PR curve plotting.
        active_pts = [pt for pt in res.points if pt.n_edges > 0]
        if active_pts:
            recalls = [pt.recall for pt in active_pts]
            precisions = [pt.precision for pt in active_pts]
            ax.plot(
                recalls,
                precisions,
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=3.6,
                linewidth=1.9,
                alpha=0.9,
                zorder=3,
            )
        bp = res.best_f1_point
        ax.scatter(
            [bp.recall],
            [bp.precision],
            s=155,
            marker="*",
            color=style["color"],
            edgecolor="#0f172a",
            linewidth=0.9,
            zorder=5,
            label=(
                f"Best F1 ({res.mode}/{res.symmetrize}): "
                f"F1={bp.f1:.3f} @ tau={bp.threshold:.2f}"
            ),
        )

    # Plot individual Bodies.
    if body_metrics_ref is not None:
        for idx, (body_id, metrics) in enumerate(body_metrics_ref.items()):
            ax.scatter(
                [metrics["recall"]],
                [metrics["precision"]],
                s=130,
                marker=_BODY_MARKERS[idx % len(_BODY_MARKERS)],
                color=_BODY_COLORS[idx % len(_BODY_COLORS)],
                edgecolor="#0f172a",
                linewidth=1.0,
                zorder=6,
                label=(
                    f"Single Body: {_short_body_name(body_id)} "
                    f"(P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f})"
                ),
            )
            ax.annotate(
                _short_body_name(body_id),
                xy=(metrics["recall"], metrics["precision"]),
                xytext=(7, -11 if idx % 2 == 0 else 8),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=_BODY_COLORS[idx % len(_BODY_COLORS)],
            )

    if hard_consensus_point is not None and hard_consensus_point.get("n_edges", 0) > 0:
        ax.scatter(
            [hard_consensus_point["recall"]],
            [hard_consensus_point["precision"]],
            s=140,
            marker="D",
            facecolors="none",
            edgecolors="#0f172a",
            linewidth=1.8,
            zorder=7,
            label=(
                "M4 Hard Consensus (mutual, >=0.67): "
                f"P={hard_consensus_point['precision']:.3f}, "
                f"R={hard_consensus_point['recall']:.3f}, "
                f"F1={hard_consensus_point['f1']:.3f}"
            ),
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Recall vs Ground-Truth Local Chart", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision vs Ground-Truth Local Chart", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(
        loc="lower left",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#cbd5e1",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_separatrix_density_control(
    stratified_regime_breakdown: Mapping[str, Mapping[str, float]],
    uniform_regime_breakdown: Mapping[str, Mapping[str, float]],
    stratified_density_stats: Mapping[str, Mapping[str, float]],
    uniform_density_stats: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    *,
    title: str = "Separatrix Density Control: Stratified vs Uniform Phase-Space Sampling",
) -> Path:
    """Compare Ghost degree, agreement weight, and true phase-space k-NN distance across regimes."""
    out = _ensure_parent(output_path)

    all_labels = sorted(
        set(stratified_regime_breakdown.keys())
        | set(uniform_regime_breakdown.keys())
        | set(stratified_density_stats.keys())
        | set(uniform_density_stats.keys())
    )
    if not all_labels:
        raise ValueError("Regime dictionaries must contain at least one regime label.")

    x = np.arange(len(all_labels), dtype=np.float64)
    width = 0.36

    panels = [
        (
            "Ghost Mean Degree",
            "Mean Undirected Degree",
            [float(stratified_regime_breakdown.get(r, {}).get("mean_degree", 0.0)) for r in all_labels],
            [float(uniform_regime_breakdown.get(r, {}).get("mean_degree", 0.0)) for r in all_labels],
            "{:.2f}",
        ),
        (
            "Mean Agreement Weight",
            "Mean Edge Agreement Weight",
            [
                float(stratified_regime_breakdown.get(r, {}).get("mean_agreement_weight", 0.0))
                for r in all_labels
            ],
            [
                float(uniform_regime_breakdown.get(r, {}).get("mean_agreement_weight", 0.0))
                for r in all_labels
            ],
            "{:.3f}",
        ),
        (
            r"True Phase-Space $k$-NN Mean Distance $\bar{r}_k$",
            r"Mean $k$-NN Distance $\bar{r}_k$ (Lower = Denser)",
            [
                float(stratified_density_stats.get(r, {}).get("mean_knn_distance", 0.0))
                for r in all_labels
            ],
            [
                float(uniform_density_stats.get(r, {}).get("mean_knn_distance", 0.0))
                for r in all_labels
            ],
            "{:.3f}",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=150)
    fig.patch.set_facecolor("white")

    n_strat_labels = [
        int(stratified_density_stats.get(r, stratified_regime_breakdown.get(r, {})).get("n_nodes", 0))
        for r in all_labels
    ]
    n_unif_labels = [
        int(uniform_density_stats.get(r, uniform_regime_breakdown.get(r, {})).get("n_nodes", 0))
        for r in all_labels
    ]
    x_tick_labels = [
        f"{r}\n(S:{ns}, U:{nu})"
        for r, ns, nu in zip(all_labels, n_strat_labels, n_unif_labels)
    ]

    for ax, (panel_title, ylabel, vals_s, vals_u, fmt) in zip(axes, panels):
        bars_s = ax.bar(
            x - width / 2.0,
            vals_s,
            width,
            label="Stratified (1:1:1)",
            color="#2563eb",
            edgecolor="#1e293b",
            linewidth=0.75,
        )
        bars_u = ax.bar(
            x + width / 2.0,
            vals_u,
            width,
            label="Uniform Phase Space",
            color="#f97316",
            edgecolor="#1e293b",
            linewidth=0.75,
        )

        max_val = max(vals_s + vals_u + [1e-6])
        ax.set_ylim(0.0, max_val * 1.24)
        for bar in list(bars_s) + list(bars_u):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max_val * 0.025,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )

        ax.set_title(panel_title, fontsize=11.0, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(x_tick_labels, fontsize=9.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _encode_png_base64(path: Path) -> str:
    data = path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def render_calibration_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained single-file HTML calibration report with Base64 PNGs."""
    out = _ensure_parent(output_path)
    cfg = summary["config"]
    pareto_strat = summary["pareto_stratified"]
    density_ctrl = summary["density_control"]

    # Build PR Pareto table rows (single bodies + 4 soft consensus best F1 points).
    first_sweep = next(iter(pareto_strat.values()))
    body_rows: list[str] = []
    for bid, bm in first_sweep["body_metrics"].items():
        body_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(bid)}</strong> (Single Body)</td>"
            "<td>—</td>"
            f"<td>{bm['precision']:.4f}</td>"
            f"<td>{bm['recall']:.4f}</td>"
            f"<td><strong>{bm['f1']:.4f}</strong></td>"
            f"<td>{int(bm['n_edges'])}</td>"
            "</tr>"
        )

    soft_rows: list[str] = []
    for key, sw in pareto_strat.items():
        bp = sw["best_f1_point"]
        soft_rows.append(
            "<tr>"
            f"<td><code>{html.escape(key)}</code></td>"
            f"<td>{bp['threshold']:.3f}</td>"
            f"<td>{bp['precision']:.4f}</td>"
            f"<td>{bp['recall']:.4f}</td>"
            f"<td><strong>{bp['f1']:.4f}</strong></td>"
            f"<td>{int(bp['n_edges'])}</td>"
            "</tr>"
        )

    hard_gt = summary["stratified_probe"]["ghost_gt_metrics"]
    hard_row = (
        "<tr class='highlight-row'>"
        "<td><strong>M4 Hard Consensus</strong> (mutual, &ge;0.67)</td>"
        f"<td>{cfg['min_agreement']:.2f}</td>"
        f"<td>{hard_gt['precision']:.4f}</td>"
        f"<td>{hard_gt['recall']:.4f}</td>"
        f"<td><strong>{hard_gt['f1']:.4f}</strong></td>"
        f"<td>{int(hard_gt['n_edges'])}</td>"
        "</tr>"
    )

    # Build Stratified vs Uniform regime density table rows.
    regime_rows: list[str] = []
    for cond_key, cond_label in (("stratified", "Stratified"), ("uniform", "Uniform")):
        rb = density_ctrl[cond_key]["regime_breakdown"]
        ds = density_ctrl[cond_key]["density_stats"]
        for regime in sorted(rb.keys()):
            r_stat = rb[regime]
            d_stat = ds[regime]
            regime_rows.append(
                "<tr>"
                f"<td>{cond_label}</td>"
                f"<td><strong>{html.escape(regime)}</strong></td>"
                f"<td>{int(r_stat['n_nodes'])}</td>"
                f"<td>{d_stat['mean_knn_distance']:.4f} (med {d_stat['median_knn_distance']:.4f})</td>"
                f"<td>{r_stat['mean_degree']:.3f}</td>"
                f"<td>{r_stat['mean_agreement_weight']:.4f}</td>"
                f"<td>{r_stat['isolated_node_ratio']:.3f}</td>"
                "</tr>"
            )

    fig_blocks: list[str] = []
    for fig_key, fig_path in figure_paths.items():
        b64 = _encode_png_base64(Path(fig_path))
        fig_blocks.append(
            "<section class='card'>"
            f"<h2>{html.escape(fig_key)}</h2>"
            f"<img src='data:image/png;base64,{b64}' alt='{html.escape(fig_key)}' />"
            "</section>"
        )

    best_single_bid, best_single_f1 = max(
        ((bid, bm["f1"]) for bid, bm in first_sweep["body_metrics"].items()),
        key=lambda kv: kv[1],
    )
    best_soft_key, best_soft_f1 = max(
        ((k, sw["best_f1_point"]["f1"]) for k, sw in pareto_strat.items()),
        key=lambda kv: kv[1],
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost M4.5 Calibration Audit Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 0;
      padding: 28px;
      line-height: 1.55;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    header {{
      background: #0f172a;
      color: #f8fafc;
      padding: 24px 28px;
      border-radius: 12px;
      margin-bottom: 22px;
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi {{
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
    .kpi .sub {{ font-size: 12px; color: #475569; margin-top: 2px; }}
    .card {{
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 22px;
    }}
    .card h2 {{ margin-top: 0; font-size: 18px; color: #0f172a; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th, td {{ padding: 9px 11px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    tr.highlight-row td {{ background: #fef2f2; }}
    img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12.5px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project Ghost — M4.5 Calibration Audit Report</h1>
      <p>World: {html.escape(str(summary['world_id']))} | Generated: {html.escape(str(summary['created_at']))} | n_train={cfg['n_train']} (seed={cfg['train_seed']}), n_eval_strat={cfg['n_eval_stratified']} (seed={cfg['eval_stratified_seed']}), n_eval_unif={cfg['n_eval_uniform']} (seed={cfg['eval_uniform_seed']}), k={cfg['k']}</p>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Best Single Body F1</div>
        <div class="value">{best_single_f1:.4f}</div>
        <div class="sub">{html.escape(best_single_bid)}</div>
      </div>
      <div class="kpi">
        <div class="label">Best Soft Consensus F1</div>
        <div class="value">{best_soft_f1:.4f}</div>
        <div class="sub">{html.escape(best_soft_key)}</div>
      </div>
      <div class="kpi">
        <div class="label">Soft vs Best Body Delta</div>
        <div class="value">{(best_soft_f1 - best_single_f1):+.4f}</div>
        <div class="sub">F1 difference on stratified holdout</div>
      </div>
      <div class="kpi">
        <div class="label">M4 Hard Consensus F1</div>
        <div class="value">{hard_gt['f1']:.4f}</div>
        <div class="sub">P={hard_gt['precision']:.3f}, R={hard_gt['recall']:.3f}, edges={int(hard_gt['n_edges'])}</div>
      </div>
    </div>

    <section class="card">
      <h2>Question 1: Soft Consensus PR Pareto Curves vs Single Bodies (Stratified Holdout)</h2>
      <table>
        <thead>
          <tr>
            <th>Model / Consensus Mode</th>
            <th>Best &tau;</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
            <th>Directed Edges</th>
          </tr>
        </thead>
        <tbody>
          {"".join(body_rows)}
          {hard_row}
          {"".join(soft_rows)}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>Question 2: Separatrix Density Control (Stratified vs Uniform Phase-Space Sampling)</h2>
      <table>
        <thead>
          <tr>
            <th>Sampling</th>
            <th>Regime</th>
            <th>n_nodes</th>
            <th>True Phase-Space k-NN Mean Dist r&#772;_k</th>
            <th>Ghost Mean Degree</th>
            <th>Mean Agreement Weight</th>
            <th>Isolated Ratio</th>
          </tr>
        </thead>
        <tbody>
          {"".join(regime_rows)}
        </tbody>
      </table>
    </section>

    {"".join(fig_blocks)}
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
