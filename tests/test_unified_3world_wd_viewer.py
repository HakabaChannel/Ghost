"""Unit and contract tests for Batch R1-C unified_3world_wd_viewer and --render-only CLI."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ghost.viz import (
    plot_alignment_and_svd_ceiling,
    plot_condition_and_weight_manifolds,
    plot_ofat_ood_decay_ablation,
    plot_three_world_causal_comparison,
    render_all_unified_3world_wd_artifacts,
    render_unified_3world_wd_html_report,
)
from ghost.viz.unified_3world_wd_viewer import _fmt, _fmt_num, _normalize_zero

_REPO_ROOT = Path(__file__).resolve().parents[1]
_VIEWER_PATH = _REPO_ROOT / "src" / "ghost" / "viz" / "unified_3world_wd_viewer.py"
_SCRIPT_PATH = _REPO_ROOT / "experiments" / "exp09_unified_3world_wd.py"
_PROD_SUMMARY_PATH = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd" / "summary.json"

_NEG_ZERO_PATTERN = re.compile(r"(?<![0-9])-0\.0+(?![0-9])")


def test_unified_3world_wd_viewer_ast_isolation() -> None:
    """INV-6: unified_3world_wd_viewer.py must NEVER import ghost.worlds, scipy, pickle, or torch."""
    source = _VIEWER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VIEWER_PATH))

    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle", "torch")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import in unified_3world_wd_viewer.py: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import in unified_3world_wd_viewer.py: {mod!r}"

    for fn in (
        plot_three_world_causal_comparison,
        plot_ofat_ood_decay_ablation,
        plot_condition_and_weight_manifolds,
        plot_alignment_and_svd_ceiling,
        render_unified_3world_wd_html_report,
        render_all_unified_3world_wd_artifacts,
    ):
        assert callable(fn)


def test_negative_zero_normalization_r7() -> None:
    """R-7: Formatting must normalize -0.0, -1e-9, -0.00004 without losing real negatives."""
    assert _normalize_zero(-0.0, digits=4) == 0.0
    assert _normalize_zero(-1e-9, digits=4) == 0.0
    assert _normalize_zero(-0.00004, digits=4) == 0.0
    assert _normalize_zero(0.0, digits=4) == 0.0
    assert _normalize_zero(-0.1234, digits=4) == pytest.approx(-0.1234)

    for digits in (2, 3, 4):
        for val in (-0.0, -1e-9, -0.00004, 0.0):
            s_plain = _fmt_num(val, digits=digits)
            s_signed = _fmt_num(val, digits=digits, signed=True)
            s_html = _fmt(val, digits=digits)
            assert not s_plain.startswith("-"), f"Negative zero string: {s_plain!r}"
            assert not s_signed.startswith("-"), f"Negative zero signed string: {s_signed!r}"
            assert not s_html.startswith("-"), f"Negative zero html string: {s_html!r}"

    assert _fmt_num(-0.1234, digits=4) == "-0.1234"
    assert _fmt_num(-0.1234, digits=4, signed=True) == "-0.1234"
    assert _fmt(-0.1234, digits=4) == "-0.1234"


def test_render_real_exp09_summary_if_present(tmp_path: Path) -> None:
    """Verify full 4 PNG + single-file HTML generation from real summary.json in tmp_path."""
    if not _PROD_SUMMARY_PATH.is_file():
        pytest.skip("Real artifacts/exp09_unified_3world_wd/summary.json not present.")

    summary = json.loads(_PROD_SUMMARY_PATH.read_text(encoding="utf-8"))
    out_dir = tmp_path / "exp09_render_real"
    rendered = render_all_unified_3world_wd_artifacts(summary, out_dir)

    expected_keys = {
        "01_three_world_causal_comparison",
        "02_ofat_ood_decay_ablation",
        "03_condition_and_weight_manifolds",
        "04_alignment_and_svd_ceiling",
        "report",
    }
    assert set(rendered.keys()) == expected_keys
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 1000

    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "PARTIAL_OR_PIVOT_REVIEW" in html_text
    assert "27.08%" in html_text
    assert "44.1%" in html_text
    assert _NEG_ZERO_PATTERN.search(html_text) is None


@pytest.mark.parametrize(
    "minimal_summary",
    [
        {},
        {
            "schema_version": "legacy_minimal_v0",
            "weight_diffusion": {
                "causal_evaluation": {
                    "pendulum": {
                        "conditions": {
                            "matched": {
                                "n_ok": 1,
                                "n_seeds": 1,
                                "frozen_probe_r2": {"mean": -1e-9, "std": 0.0},
                                "ref_ghost_calibrated_alignment": {"mean": 0.5, "std": 0.0},
                                "holdout_r2": {"mean": 0.8, "std": 0.0},
                                "gt_cal": {"mean": 0.25, "std": 0.0},
                            }
                        }
                    }
                }
            },
        },
    ],
)
def test_minimal_legacy_schema_backward_compatibility_r7(
    tmp_path: Path,
    minimal_summary: dict[str, Any],
) -> None:
    """R-7: Viewer must gracefully render 4 PNGs + HTML even when optional sections are missing."""
    out_dir = tmp_path / "legacy_render"
    rendered = render_all_unified_3world_wd_artifacts(minimal_summary, out_dir)
    assert len(rendered) == 5
    for path in rendered.values():
        assert path.is_file()
        assert path.stat().st_size > 500
    html_text = rendered["report"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert _NEG_ZERO_PATTERN.search(html_text) is None


@pytest.mark.slow
def test_exp09_cli_help_and_render_only_read_only(tmp_path: Path) -> None:
    """Verify --help advertises --render-only and --render-only never modifies summary.json."""
    proc_help = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_help.returncode == 0, f"--help failed: {proc_help.stderr}"
    assert "--render-only" in proc_help.stdout

    work_dir = tmp_path / "cli_render_only"
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_file = work_dir / "summary.json"
    minimal_payload = {
        "schema_version": "exp09_unified_3world_wd_v1",
        "mode": "minimal_test",
        "go_pivot_evaluation": {"verdict": "PARTIAL_OR_PIVOT_REVIEW", "passed_gates": [], "failed_gates": []},
    }
    summary_file.write_text(json.dumps(minimal_payload, indent=2), encoding="utf-8")
    before_hash = hashlib.sha256(summary_file.read_bytes()).hexdigest()

    proc_render = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--render-only", "--output-dir", str(work_dir)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_render.returncode == 0, f"--render-only failed: {proc_render.stderr}"
    after_hash = hashlib.sha256(summary_file.read_bytes()).hexdigest()
    assert before_hash == after_hash
    for fname in (
        "01_three_world_causal_comparison.png",
        "02_ofat_ood_decay_ablation.png",
        "03_condition_and_weight_manifolds.png",
        "04_alignment_and_svd_ceiling.png",
        "report.html",
    ):
        assert (work_dir / fname).is_file()
