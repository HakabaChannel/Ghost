"""Contract, AST, World-Spec, Config-Signature OFAT, and Quick/Resume E2E tests for W6-B (exp15)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP15_SCRIPT = REPO_ROOT / "experiments" / "exp15_group_ood_and_exec.py"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp15_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_exp15_group_ood_and_exec_mod", str(EXP15_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _max_abs_diff_nested(a: Any, b: Any) -> float:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        assert a == b
        return 0.0
    if isinstance(a, str) and isinstance(b, str):
        assert a == b
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b)
        return max((_max_abs_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        assert set(a.keys()) == set(b.keys())
        return max((_max_abs_diff_nested(a[k], b[k]) for k in a.keys()), default=0.0)
    raise AssertionError(f"Type mismatch: {type(a)} vs {type(b)}")


def test_exp15_ast_no_pickle_no_torch_save_load_no_bare_assert() -> None:
    src = EXP15_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP15_SCRIPT))

    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert (
        len(bare_asserts) == 0
    ), f"Found {len(bare_asserts)} bare assert statements in {EXP15_SCRIPT}"

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "pickle" not in imported_roots, f"Forbidden pickle import in {EXP15_SCRIPT}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(
                    f"Forbidden torch.{node.attr} call in {EXP15_SCRIPT}"
                )


def test_exp15_world_specs_19_full_and_7_quick() -> None:
    from ghost.worlds.group.algebra import (
        _build_group_structure,
        compute_exact_group_diameter,
    )

    mod = _load_exp15_module()
    full_specs = mod.build_world_specs(quick=False)
    assert len(full_specs) == 19

    # Mechanical unique-word pool feasibility guard across ALL 19 production worlds:
    # every group state must have at least ceil(pool_size / |G|) distinct words of length <= seq_len.
    for sp in full_specs:
        _, _, mul, _, _, _ = _build_group_structure(sp.params)
        n_states, n_gens = mul.shape
        dp = [0] * n_states
        dp[0] = 1
        totals = list(dp)
        for _ in range(sp.params.seq_len):
            ndp = [0] * n_states
            for u in range(n_states):
                c = dp[u]
                if c:
                    for a in range(n_gens):
                        ndp[int(mul[u, a])] += c
            dp = ndp
            for u in range(n_states):
                totals[u] += dp[u]
        min_words = min(totals)
        need_per_state = (sp.params.pool_size + n_states - 1) // n_states
        assert min_words >= need_per_state, (
            f"{sp.key}: rarest state has only {min_words} distinct words at "
            f"seq_len={sp.params.seq_len}, but pool_size={sp.params.pool_size} "
            f"requires >= {need_per_state} per state."
        )

    keys = [sp.key for sp in full_specs]
    assert len(set(keys)) == 19, "Duplicate world keys detected in full specs"
    assert [sp.spec_index for sp in full_specs] == list(range(19))

    by_role: dict[str, list[Any]] = {}
    for sp in full_specs:
        by_role.setdefault(sp.role, []).append(sp)

    assert len(by_role["corpus"]) == 12
    assert len(by_role["holdout"]) == 3
    assert len(by_role["ladder"]) == 2
    assert len(by_role["contrast"]) == 2

    # All 15 target D_n worlds (12 corpus + 3 holdout) must be j=3 unified, gcd(n, 3) == 1, full_diam <= seq_len
    for sp in by_role["corpus"] + by_role["holdout"]:
        assert sp.params.group_family == "dihedral"
        assert sp.params.extra_rot_step == 3
        assert math.gcd(sp.params.order_n, 3) == 1
        full_diam = compute_exact_group_diameter(
            sp.params.group_family,
            order_n=sp.params.order_n,
            cyclic_order=sp.params.cyclic_order,
            extra_rot_step=sp.params.extra_rot_step,
        )
        assert full_diam <= sp.params.seq_len, (
            f"{sp.key}: full_diam={full_diam} > seq_len={sp.params.seq_len}"
        )

    assert {sp.key for sp in by_role["holdout"]} == {
        "holdout_d82_j3_s342",
        "holdout_d88_j3_s342",
        "holdout_d91_j3_s342",
    }

    # Shared anchor d80_j3_s42 participates in corpus, diameter ladder, and solvability contrast
    anchor = next(sp for sp in full_specs if sp.key == "d80_j3_s42")
    assert anchor.role == "corpus"
    assert anchor.is_diameter_ladder is True
    assert anchor.is_solvability_contrast is True

    ladder_specs = [sp for sp in full_specs if sp.is_diameter_ladder]
    assert {sp.key for sp in ladder_specs} == {
        "ladder_d80_j11_s42",
        "ladder_d80_j4_s42",
        "d80_j3_s42",
    }

    contrast_specs = [sp for sp in full_specs if sp.is_solvability_contrast]
    assert {sp.key for sp in contrast_specs} == {
        "d80_j3_s42",
        "contrast_s4_x_z7_s42",
        "contrast_symmetric_s5_s42",
    }

    # Quick mode subset: 7 unique worlds (4 corpus + 1 holdout + 1 ladder + 1 contrast)
    quick_specs = mod.build_world_specs(quick=True)
    assert len(quick_specs) == 7
    quick_keys = [sp.key for sp in quick_specs]
    assert len(set(quick_keys)) == 7
    assert set(quick_keys) == {
        "d80_j3_s42",
        "d83_j3_s42",
        "d85_j3_s42",
        "d86_j3_s42",
        "holdout_d82_j3_s342",
        "ladder_d80_j11_s42",
        "contrast_s4_x_z7_s42",
    }
    assert set(quick_keys).issubset(set(keys))
    assert sum(1 for sp in quick_specs if sp.role == "corpus") == 4
    assert sum(1 for sp in quick_specs if sp.role == "holdout") == 1
    assert sum(1 for sp in quick_specs if sp.role == "ladder") == 1
    assert sum(1 for sp in quick_specs if sp.role == "contrast") == 1


def test_exp15_config_signature_ofat() -> None:
    mod = _load_exp15_module()
    specs = mod.build_world_specs(quick=True)
    sp0 = specs[0]
    sp1 = specs[1]

    base_kwargs = {
        "quick": True,
        "use_bf16": False,
        "split_sizes": dict(mod.QUICK_SPLIT_SIZES),
        "body_epochs": 6,
        "n_perm_cal": 20,
    }
    base_sig = mod.compute_world_config_signature(sp0, **base_kwargs)
    assert isinstance(base_sig, str) and len(base_sig) == 64
    assert mod.compute_world_config_signature(sp0, **base_kwargs) == base_sig

    # OFAT: changing any single factor must alter the signature
    assert mod.compute_world_config_signature(sp1, **base_kwargs) != base_sig
    assert (
        mod.compute_world_config_signature(sp0, **{**base_kwargs, "quick": False})
        != base_sig
    )
    assert (
        mod.compute_world_config_signature(sp0, **{**base_kwargs, "use_bf16": True})
        != base_sig
    )
    assert (
        mod.compute_world_config_signature(sp0, **{**base_kwargs, "body_epochs": 7})
        != base_sig
    )
    assert (
        mod.compute_world_config_signature(sp0, **{**base_kwargs, "n_perm_cal": 21})
        != base_sig
    )
    alt_splits = dict(mod.QUICK_SPLIT_SIZES)
    alt_splits["train"] = alt_splits["train"] + 1
    assert (
        mod.compute_world_config_signature(
            sp0, **{**base_kwargs, "split_sizes": alt_splits}
        )
        != base_sig
    )
    assert (
        mod.compute_world_config_signature(
            sp0,
            **{**base_kwargs, "ghost_state_sampling_version": "legacy_bfs_v1"},
        )
        != base_sig
    )


@pytest.mark.slow
def test_exp15_quick_e2e_and_resume_contract(tmp_path: Path) -> None:
    from ghost.genesis import TwoAxisOODDetector

    out1 = tmp_path / "out_fresh"
    out2 = tmp_path / "out_resume"
    ckpt_dir = tmp_path / "checkpoints"

    base_cmd = [
        sys.executable,
        str(EXP15_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--checkpoint-dir",
        str(ckpt_dir),
    ]

    # 1. Fresh --quick run
    subprocess.run(
        base_cmd + ["--output-dir", str(out1)],
        cwd=str(REPO_ROOT),
        check=True,
    )

    s1_path = out1 / "summary.json"
    d1_path = out1 / "ood_detector_6world.json"
    assert s1_path.exists()
    assert d1_path.exists()

    s1 = json.loads(
        s1_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    assert s1["schema_version"] == "exp15_group_ood_and_exec_v1"
    assert s1["quick_mode"] is True
    assert s1["resume_audit"]["n_trained"] == 7
    assert s1["resume_audit"]["n_resumed"] == 0

    for sec_key in (
        "section1_worlds_and_bodies",
        "section2_contrasts_and_ladders",
        "section3_5w_to_6w_closure",
        "section4_track_g_mode1_and_commutator",
        "section5_track_a_and_atlas_v1_schema",
        "gates",
    ):
        assert sec_key in s1, f"Missing required key {sec_key!r} in summary.json"

    for gate_key in ("W6B-G1", "W6B-G2", "W6B-G3", "W6B-G4", "W6B-G5"):
        assert gate_key in s1["gates"]
        assert s1["gates"][gate_key]["status"] in ("PASS", "FAIL")
        assert s1["gates"][gate_key]["quick_mode"] is True

    # Track G gate W6B-G3 must PASS even in --quick mode
    assert s1["gates"]["W6B-G3"]["status"] == "PASS"

    # Verify 6W detector JSON & zero drift on existing 5 clusters
    s3_1 = s1["section3_5w_to_6w_closure"]
    assert s3_1["atlas_5w_audit"]["max_axis1_threshold_drift"] == 0.0
    assert s3_1["atlas_6w_expansion_audit"]["max_existing_5_cluster_threshold_drift"] == 0.0
    assert s3_1["atlas_6w_expansion_audit"]["roundtrip_max_abs_diff"] == 0.0

    det_6w_1 = TwoAxisOODDetector.from_json(d1_path.read_text(encoding="utf-8"))
    assert set(det_6w_1.per_cluster_thresholds.keys()) == {
        "pendulum",
        "lorenz",
        "modular",
        "maze",
        "dyck",
        "group",
    }

    # Verify per-world overlap == 0.0 and atomic safetensors checkpoints exist
    assert len(s1["section1_worlds_and_bodies"]) == 7
    for w_key, w_rec in s1["section1_worlds_and_bodies"].items():
        assert w_rec["string_overlap_rate"] == 0.0
        w_ckpt = ckpt_dir / w_key
        assert (w_ckpt / "world_result.json").exists()
        assert (w_ckpt / "transformer.safetensors").exists()
        assert (w_ckpt / "gru.safetensors").exists()
        assert (w_ckpt / "pair_cnn.safetensors").exists()

    # 2. --resume run against identical checkpoint dir
    subprocess.run(
        base_cmd + ["--resume", "--output-dir", str(out2)],
        cwd=str(REPO_ROOT),
        check=True,
    )

    s2_path = out2 / "summary.json"
    d2_path = out2 / "ood_detector_6world.json"
    assert s2_path.exists()
    assert d2_path.exists()

    s2 = json.loads(
        s2_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    assert s2["resume_audit"]["n_resumed"] == 7
    assert s2["resume_audit"]["n_trained"] == 0

    det_6w_2 = TwoAxisOODDetector.from_json(d2_path.read_text(encoding="utf-8"))
    assert _max_abs_diff_nested(det_6w_1.to_dict(), det_6w_2.to_dict()) == 0.0

    # Key metrics must match between fresh and resumed runs
    assert s2["gates"]["W6B-G1"]["status"] == s1["gates"]["W6B-G1"]["status"]
    assert s2["gates"]["W6B-G2"]["status"] == s1["gates"]["W6B-G2"]["status"]
    assert s2["gates"]["W6B-G3"]["status"] == s1["gates"]["W6B-G3"]["status"]
    assert s2["gates"]["W6B-G4"]["status"] == s1["gates"]["W6B-G4"]["status"]
    assert s2["gates"]["W6B-G5"]["status"] == s1["gates"]["W6B-G5"]["status"]
    assert (
        s2["section3_5w_to_6w_closure"]["corpus_5w_detection"]["n_unknown_frontier_5w"]
        == s1["section3_5w_to_6w_closure"]["corpus_5w_detection"]["n_unknown_frontier_5w"]
    )
    assert (
        s2["section3_5w_to_6w_closure"]["broken_noise_6w"]["quadrant_rejection_rate"]
        == s1["section3_5w_to_6w_closure"]["broken_noise_6w"]["quadrant_rejection_rate"]
    )
    for fam_key, fam1 in s1["section4_track_g_mode1_and_commutator"]["families"].items():
        fam2 = s2["section4_track_g_mode1_and_commutator"]["families"][fam_key]
        assert fam2["mode1_matched"] == fam1["mode1_matched"]
        assert fam2["commutator_norm"] == fam1["commutator_norm"]
