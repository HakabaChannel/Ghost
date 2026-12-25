"""Contract tests for Batch R2-B main experiment (experiments/exp10_maze_ood_and_4world.py)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ghost.genesis import ConditionalWeightDiffusion, TwoAxisOODDetector

SCRIPT_PATH = _REPO_ROOT / "experiments" / "exp10_maze_ood_and_4world.py"


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def test_exp10_script_ast_invariants() -> None:
    """Verify zero bare assert, zero pickle imports, and zero torch.save/torch.load calls."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_PATH))

    assert_lines: list[int] = []
    forbidden_imports: list[str] = []
    forbidden_calls: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_lines.append(int(node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pickle" or alias.name.startswith("pickle."):
                    forbidden_imports.append(f"import {alias.name} (L{node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "pickle" or mod.startswith("pickle."):
                forbidden_imports.append(f"from {mod} import ... (L{node.lineno})")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("save", "load") and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "torch":
                    forbidden_calls.append(f"torch.{node.func.attr} (L{node.lineno})")

    assert not assert_lines, f"Bare assert found in {SCRIPT_PATH} at lines: {assert_lines}"
    assert not forbidden_imports, f"Forbidden pickle imports found: {forbidden_imports}"
    assert not forbidden_calls, f"Forbidden torch.save/load calls found: {forbidden_calls}"


@pytest.mark.slow
def test_exp10_quick_end_to_end_contract(tmp_path: Path) -> None:
    """Run exp10_maze_ood_and_4world.py in --quick mode and verify schema, artifacts, and invariants."""
    from experiments.exp10_maze_ood_and_4world import run_experiment

    out_dir = tmp_path / "exp10_quick_contract"
    summary = run_experiment(quick=True, output_dir=out_dir)

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()

    # Strictly parse JSON rejecting NaN/Infinity
    parsed = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    assert parsed["schema_version"] == "exp10_maze_ood_v1"
    assert parsed["quick_mode"] is True

    required_top_keys = {
        "schema_version",
        "created_at",
        "quick_mode",
        "total_elapsed_sec",
        "hyperparams",
        "maze_corpus",
        "r1_lowo_validation",
        "three_world_ood",
        "four_world_fault_closure",
        "four_world_wd",
        "ofat_cond_ood_decay",
        "gates",
    }
    missing = required_top_keys - set(parsed.keys())
    assert not missing, f"Missing required top-level keys: {sorted(missing)}"

    # Verify Maze corpus & unseen holdout invariants
    maze_sec = parsed["maze_corpus"]
    assert maze_sec["holdout_vs_corpus_world_overlap_ratio"] == 0.0
    all_maze_bodies = list(maze_sec["corpus_bodies"]) + list(maze_sec["unseen_holdout_bodies"])
    assert len(all_maze_bodies) >= 8
    for body in all_maze_bodies:
        assert body["split_overlap_ratio"] == 0.0
        assert body["adapter_frozen_verified"] is True
        assert all(not collapsed for collapsed in body["is_collapsed"].values())

    # Verify serialized artifacts exist and roundtrip cleanly
    wd_path = out_dir / "weight_diffusion_4world.safetensors"
    ood_3w_path = out_dir / "ood_detector_3world.json"
    ood_4w_path = out_dir / "ood_detector_4world.json"
    manifest_4w_path = out_dir / "corpus_4world" / "corpus_manifest_4world.json"

    assert wd_path.is_file()
    assert ood_3w_path.is_file()
    assert ood_4w_path.is_file()
    assert manifest_4w_path.is_file()

    reloaded_wd = ConditionalWeightDiffusion.load(wd_path)
    assert reloaded_wd.config.latent_dim == parsed["four_world_wd"]["config"]["latent_dim"]
    assert parsed["four_world_wd"]["checkpoint_roundtrip_verified"] is True
    assert parsed["four_world_wd"]["checkpoint_roundtrip_max_abs_diff"] == 0.0
    assert parsed["four_world_wd"]["corpus_safetensors_roundtrip_max_abs_diff"] == 0.0

    det_3w = TwoAxisOODDetector.from_json(ood_3w_path.read_text(encoding="utf-8"))
    det_4w = TwoAxisOODDetector.from_json(ood_4w_path.read_text(encoding="utf-8"))
    assert det_3w.is_fitted
    assert det_4w.is_fitted
    assert det_4w.atlas_size > det_3w.atlas_size
    assert parsed["three_world_ood"]["detector_json_roundtrip_max_abs_diff"] == 0.0
    assert parsed["four_world_fault_closure"]["detector_json_roundtrip_max_abs_diff"] == 0.0

    # Verify OFAT cond_ood_decay in-domain bit-invariance
    ofat_sec = parsed["ofat_cond_ood_decay"]
    assert ofat_sec["matched_max_abs_diff_all_worlds"] == 0.0
    for wname in ("pendulum", "lorenz", "modular", "maze"):
        w_cmp = ofat_sec["comparison_on_vs_off"][wname]
        assert w_cmp["matched"]["weight_max_abs_diff"] == 0.0
        assert w_cmp["matched"]["ood_gate_on"] == pytest.approx(1.0)
        assert w_cmp["matched"]["ood_gate_off"] == pytest.approx(1.0)

    # Verify summary matches return value schema
    assert summary["schema_version"] == "exp10_maze_ood_v1"
    assert isinstance(parsed["gates"]["R2-G1"], str)
    assert np.isfinite(parsed["three_world_ood"]["phase_transition_curve"]["spearman_rho_all_corpus"])
