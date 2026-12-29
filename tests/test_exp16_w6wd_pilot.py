"""Contract, AST, dispersed_thinning_v2 capacity, and --quick pilot smoke tests for exp16_w6wd_pilot."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_SCRIPT = REPO_ROOT / "experiments" / "exp16_w6wd_pilot.py"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_pilot_module() -> Any:
    spec = importlib.util.spec_from_file_location("_test_exp16_w6wd_pilot_mod", str(PILOT_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_exp16_pilot_ast_no_pickle_no_torch_save_load_no_bare_assert() -> None:
    src = PILOT_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PILOT_SCRIPT))

    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0, f"Found {len(bare_asserts)} bare asserts in {PILOT_SCRIPT}"

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "pickle" not in imported_roots

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.{node.attr} in {PILOT_SCRIPT}")


def test_exp16_pilot_w6_regimes_dispersed_thinning_and_dp_capacity() -> None:
    from ghost.worlds.group import FiniteGroupParams, FiniteGroupWorld
    from ghost.worlds.group.algebra import GHOST_STATE_SAMPLING_VERSION

    assert GHOST_STATE_SAMPLING_VERSION == "dispersed_thinning_v2"
    mod = _load_pilot_module()
    assert len(mod.W6_REGIME_SPECS) == 4

    for spec in mod.W6_REGIME_SPECS:
        for quick in (False, True):
            pool_size = spec.quick_pool_size if quick else spec.full_pool_size
            n_train = spec.quick_train if quick else spec.full_train
            n_probe = spec.quick_probe_train if quick else spec.full_probe_train
            n_eval = spec.quick_eval if quick else spec.full_eval
            n_ghost = spec.quick_ghost_pool if quick else spec.full_ghost_pool

            params = FiniteGroupParams(
                group_family="dihedral",
                order_n=spec.order_n,
                extra_rot_step=spec.extra_rot_step,
                seq_len=spec.seq_len,
                world_seed=spec.world_seed,
                pool_size=pool_size,
            )
            dp_info = mod._check_dp_word_capacity(params, f"{spec.name}_q{quick}")
            assert dp_info["min_words_per_state"] >= dp_info["required_per_state"]

            world = FiniteGroupWorld(params)
            assert 10 < n_ghost <= world.n_ghost_reserve
            assert n_train + n_probe + n_eval + n_ghost <= pool_size

            splits = world.sample_disjoint_splits(
                {
                    "ghost_pool": n_ghost,
                    "train": n_train,
                    "probe_train": n_probe,
                    "eval": n_eval,
                },
                seed=spec.world_seed + 900,
            )
            assert world.compute_string_overlap_rate(splits) == 0.0
            assert world.diameter <= spec.seq_len


def test_exp16_pilot_output_dir_guard(tmp_path: Path) -> None:
    mod = _load_pilot_module()
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(REPO_ROOT / "artifacts" / "exp16_w6wd_pilot")
    allowed = mod.validate_output_dir(
        REPO_ROOT / "artifacts" / "exp16_w6wd_pilot",
        allow_artifacts_output=True,
    )
    assert allowed.name == "exp16_w6wd_pilot"
    ok_tmp = mod.validate_output_dir(tmp_path / "pilot_out")
    assert ok_tmp.name == "pilot_out"


@pytest.mark.slow
def test_exp16_pilot_quick_e2e_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp16_pilot_quick"
    subprocess.run(
        [
            sys.executable,
            str(PILOT_SCRIPT),
            "--quick",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["schema_version"] == "exp16_w6wd_pilot_v1"
    assert summary["quick_mode"] is True
    assert summary["canonical_lora_shape"]["trainable_param_count"] == 50_176
    assert summary["canonical_lora_shape"]["n_layer_groups"] == 13

    regimes = summary["w6_regimes"]
    assert set(regimes.keys()) == {
        "d80_j3_exp15_ref",
        "d80_j3_scaled",
        "d30_j3_aligned",
        "d40_j3_aligned",
    }
    for rname, rec in regimes.items():
        assert rec["all_finite"] is True, f"{rname} had non-finite metrics"
        assert rec["is_collapsed"] is False, f"{rname} collapsed"
        assert rec["string_overlap_rate"] == 0.0
        assert rec["frozen_non_lora_max_abs_diff"] == 0.0
        assert math.isfinite(rec["direct_acc"])
        assert math.isfinite(rec["probe_acc"])
        assert rec["final_lora_l2"] > 0.0

    svd = summary["joint_6w_svd_comparison"]
    assert svd["dir_l2_ratio"] <= 1.05
    assert "norm_decoupled_group" in svd["modes"]
    assert "coord_zscore" in svd["modes"]
    assert "recommended_w6_regime" in summary
    assert set(summary["pilot_calibrated_gates"].keys()) >= {
        "S3B-G1",
        "S3B-G2",
        "S3B-G3",
        "S3B-G4",
        "S3B-G5",
    }
