"""Domain-agnostic visualization & HTML report builder for M6.5 Instrument Upgrade (R6.5-3).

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

_CONDITION_ORDER = ("final_equal", "best_layer_equal", "best_layer_weighted")
_CONDITION_LABELS = {
    "final_equal": "1. Final Layer\n+ Equal",
    "best_layer_equal": "2. Best Layer\n+ Equal",
    "best_layer_weighted": "3. Best Layer\n+ Calib-Weighted",
}
_CONDITION_COLORS = {
    "final_equal": "#64748b",
    "best_layer_equal": "#2563eb",
    "best_layer_weighted": "#0f766e",
}
_WORLD_COLORS = ("#2563eb", "#dc2626", "#0f766e", "#7c3aed")
_WORLD_MARKERS = ("o", "s", "^", "D")


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def plot_layer_selection_ablation(
    worlds_summary: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
    *,
    title: str = "M6.5 Instrument Upgrade: Unsupervised Layer Selection & Calibration-Weighted Consensus",
) -> Path:
    """Plot 2-world ablation comparing Calibrated Alignment, Precision, Recall, and F1."""
    if not worlds_summary:
        raise ValueError("worlds_summary must be a non-empty mapping.")
    out = _ensure_parent(output_path)

    world_items = list(worlds_summary.items())
    n_worlds = len(world_items)
    fig, axes = plt.subplots(1, n_worlds, figsize=(7.2 * n_worlds, 5.8), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    metric_specs = [
        ("Calibrated\nAlignment", lambda c: float(c["calibrated_alignment"])),
        ("Soft Best\nPrecision", lambda c: float(c["soft_best"]["precision"])),
        ("Soft Best\nRecall", lambda c: float(c["soft_best"]["recall"])),
        ("Soft Best\nF1", lambda c: float(c["soft_best"]["f1"])),
        ("Hard Ghost\nF1", lambda c: float(c["hard_ghost"]["f1"])),
    ]
    x = np.arange(len(metric_specs), dtype=np.float64)
    width = 0.25

    for col_idx, (w_key, w_data) in enumerate(world_items):
        ax = axes[0, col_idx]
        ablation = w_data["ablation"]
        w_label = str(w_data.get("label", w_key))
        ls = w_data["layer_selection"]

        for cond_idx, cond_key in enumerate(_CONDITION_ORDER):
            cond = ablation[cond_key]
            vals = [fn(cond) for _, fn in metric_specs]
            offset = (cond_idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=_CONDITION_LABELS[cond_key].replace("\n", " "),
                color=_CONDITION_COLORS[cond_key],
                edgecolor="#0f172a",
                linewidth=0.7,
                alpha=0.92,
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(h, 0.0) + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0f172a",
                    rotation=90,
                )

        sel_str = ", ".join(
            f"{bid.split('_')[-1]}:{lname}"
            for bid, lname in ls["selected_layers"].items()
        )
        w_str = ", ".join(
            f"{bid.split('_')[-1]}={w:.2f}"
            for bid, w in ls["body_reliability_weights"].items()
        )
        ax.set_title(
            f"{w_label}\nSelected: [{sel_str}] | Weights: [{w_str}]",
            fontsize=9.8,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metric_specs], fontsize=8.8)
        ax.set_ylabel("Score", fontsize=9.8, fontweight="bold")
        ax.set_ylim(0.0, 1.18)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_lcc_nonzero_spectrum_comparison(
    worlds_summary: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
    *,
    title: str = "M6.5 LCC Non-Zero Normalized Laplacian Spectrum Comparison (Pendulum vs Lorenz)",
) -> Path:
    """Compare LCC non-zero Laplacian eigenvalues (lambda_2 .. lambda_9) & Fiedler values across worlds."""
    if not worlds_summary:
        raise ValueError("worlds_summary must be a non-empty mapping.")
    out = _ensure_parent(output_path)

    world_items = list(worlds_summary.items())
    panels = [
        ("hard_ghost", "Hard Consensus Ghost (LCC Non-Zero Spectrum)"),
        ("soft_best_f1_ghost", "Max-F1 Soft Consensus Ghost (LCC Non-Zero Spectrum)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=150)
    fig.patch.set_facecolor("white")

    for ax, (spec_key, panel_title) in zip(axes, panels):
        max_len = 0
        max_val = 0.1
        for w_idx, (w_key, w_data) in enumerate(world_items):
            fp = w_data["lcc_spectra"][spec_key]
            spec = [float(v) for v in fp.get("lcc_nonzero_laplacian_spectrum", [])]
            fiedler = float(fp.get("lcc_fiedler_value", 0.0))
            lcc_n = int(fp.get("lcc_n_nodes", 0))
            total_n = int(fp.get("n_nodes", 0))
            n_comp = int(fp.get("n_connected_components", 0))
            w_label = str(w_data.get("label", w_key))
            color = _WORLD_COLORS[w_idx % len(_WORLD_COLORS)]
            marker = _WORLD_MARKERS[w_idx % len(_WORLD_MARKERS)]

            if spec:
                xs = np.arange(2, 2 + len(spec), dtype=np.int64)
                max_len = max(max_len, len(spec))
                max_val = max(max_val, max(spec))
                ax.plot(
                    xs,
                    spec,
                    marker=marker,
                    linewidth=2.2,
                    markersize=6.5,
                    color=color,
                    label=(
                        f"{w_label} (LCC={lcc_n}/{total_n}, comp={n_comp}, "
                        f"lambda_2={fiedler:.4f})"
                    ),
                )
                ax.annotate(
                    f"Fiedler={fiedler:.4f}",
                    xy=(2, spec[0]),
                    xytext=(12, 10 if w_idx % 2 == 0 else -18),
                    textcoords="offset points",
                    fontsize=8.3,
                    fontweight="bold",
                    color=color,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0},
                )
            else:
                ax.plot(
                    [],
                    [],
                    marker=marker,
                    color=color,
                    label=f"{w_label} (LCC={lcc_n}/{total_n}, empty spectrum)",
                )

        if max_len > 0:
            ticks = list(range(2, 2 + max_len))
            ax.set_xticks(ticks)
            ax.set_xticklabels([rf"$\lambda_{{{i}}}$" for i in ticks], fontsize=9.5)
        ax.set_ylim(-0.02, min(2.05, max_val * 1.25 + 0.05))
        ax.set_xlabel("Non-Zero Eigenvalue Index on LCC", fontsize=9.8, fontweight="bold")
        ax.set_ylabel(r"Normalized Laplacian Eigenvalue $\lambda_i$", fontsize=9.8, fontweight="bold")
        ax.set_title(panel_title, fontsize=11.0, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_upgrade_html_report(
    summary: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    output_path: str | Path,
) -> Path:
    """Render a self-contained single-file HTML report with Base64-embedded PNGs."""
    out = _ensure_parent(output_path)
    cfg = summary["config"]
    worlds = summary["worlds"]

    # 1. Layer selection & reliability weight rows.
    ls_rows: list[str] = []
    for w_key, w_data in worlds.items():
        ls = w_data["layer_selection"]
        w_label = html.escape(str(w_data.get("label", w_key)))
        sel_str = ", ".join(
            f"<code>{html.escape(bid)}</code>: <strong>{html.escape(lname)}</strong>"
            for bid, lname in ls["selected_layers"].items()
        )
        w_str = ", ".join(
            f"<code>{html.escape(bid)}</code>: {w:.3f}"
            for bid, w in ls["body_reliability_weights"].items()
        )
        ls_rows.append(
            "<tr>"
            f"<td><strong>{w_label}</strong></td>"
            f"<td>{sel_str}</td>"
            f"<td>{ls['baseline_mean_calibrated_alignment']:.4f} &rarr; "
            f"<strong>{ls['mean_calibrated_alignment']:.4f}</strong> "
            f"({ls['alignment_gain']:+.4f})</td>"
            f"<td>{w_str}</td>"
            "</tr>"
        )

    # 2. 2-world ablation comparison rows.
    ablation_rows: list[str] = []
    for w_key, w_data in worlds.items():
        w_label = html.escape(str(w_data.get("label", w_key)))
        for cond_key in _CONDITION_ORDER:
            cond = w_data["ablation"][cond_key]
            sb = cond["soft_best"]
            hg = cond["hard_ghost"]
            ablation_rows.append(
                "<tr>"
                f"<td><strong>{w_label}</strong></td>"
                f"<td>{html.escape(str(cond['label']))}</td>"
                f"<td>{cond['calibrated_alignment']:.4f}</td>"
                f"<td>{sb['precision']:.4f}</td>"
                f"<td>{sb['recall']:.4f}</td>"
                f"<td><strong>{sb['f1']:.4f}</strong> (<code>{html.escape(str(cond['soft_best_mode']))}</code> @ &tau;={sb['threshold']:.3f})</td>"
                f"<td>{hg['f1']:.4f} (P={hg['precision']:.3f}, R={hg['recall']:.3f}, E={int(hg['n_edges'])})</td>"
                "</tr>"
            )

    # 3. LCC non-zero spectrum rows.
    spec_rows: list[str] = []
    for w_key, w_data in worlds.items():
        w_label = html.escape(str(w_data.get("label", w_key)))
        for ghost_key, ghost_label in (
            ("hard_ghost", "Hard Consensus Ghost"),
            ("soft_best_f1_ghost", "Max-F1 Soft Ghost"),
        ):
            fp = w_data["lcc_spectra"][ghost_key]
            spec_str = ", ".join(f"{v:.4f}" for v in fp["lcc_nonzero_laplacian_spectrum"])
            spec_rows.append(
                "<tr>"
                f"<td><strong>{w_label}</strong></td>"
                f"<td>{ghost_label}</td>"
                f"<td>{int(fp['lcc_n_nodes'])} / {int(fp['n_nodes'])} (edges={int(fp['lcc_n_edges'])}, comp={int(fp['n_connected_components'])})</td>"
                f"<td><strong>{float(fp['lcc_fiedler_value']):.5f}</strong></td>"
                f"<td><code>[{spec_str}]</code></td>"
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

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Ghost M6.5 Instrument Upgrade Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 0;
      padding: 28px;
      line-height: 1.55;
    }}
    .container {{ max-width: 1260px; margin: 0 auto; }}
    header {{
      background: #0f172a;
      color: #f8fafc;
      padding: 24px 28px;
      border-radius: 12px;
      margin-bottom: 22px;
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
    .card {{
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 22px;
    }}
    .card h2 {{ margin-top: 0; font-size: 18px; color: #0f172a; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Project Ghost — M6.5 Instrument Upgrade Report</h1>
      <p>Generated: {html.escape(str(summary['created_at']))} | k={cfg['k']}, metric={html.escape(str(cfg['metric']))}, min_agreement={cfg['min_agreement']} | quick={cfg['quick']}</p>
    </header>

    <section class="card">
      <h2>1. Unsupervised Best-Layer Selection &amp; Reliability Weights (Zero GT Leakage)</h2>
      <table>
        <thead>
          <tr>
            <th>World</th>
            <th>Selected Layers</th>
            <th>Mean Calibrated Alignment (Final &rarr; Selected)</th>
            <th>Body Reliability Weights</th>
          </tr>
        </thead>
        <tbody>
          {"".join(ls_rows)}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>2. Cross-World 2x2 Ablation: Final Layer vs Best Layer vs Calibration-Weighted Soft Consensus</h2>
      <table>
        <thead>
          <tr>
            <th>World</th>
            <th>Condition</th>
            <th>Calibrated Alignment</th>
            <th>Soft Precision</th>
            <th>Soft Recall</th>
            <th>Soft Best F1</th>
            <th>Hard Ghost F1</th>
          </tr>
        </thead>
        <tbody>
          {"".join(ablation_rows)}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>3. LCC Non-Zero Normalized Laplacian Spectrum (&lambda;<sub>2</sub> .. &lambda;<sub>9</sub>) &amp; Fiedler Value</h2>
      <table>
        <thead>
          <tr>
            <th>World</th>
            <th>Ghost Type</th>
            <th>LCC Size</th>
            <th>Fiedler Value (&lambda;<sub>2</sub>)</th>
            <th>LCC Non-Zero Spectrum (&lambda;<sub>2</sub> .. &lambda;<sub>9</sub>)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(spec_rows)}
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
