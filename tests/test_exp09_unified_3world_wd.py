"""Fast contract and schema tests for Batch R1-B exp09_unified_3world_wd.py."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "experiments" / "exp09_unified_3world_wd.py"


def _load_exp09_module() -> Any:
    spec = importlib.util.spec_from_file_location("exp09_unified_3world_wd", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_exp09_ast_forbids_pickle_scipy_and_torch_save_load() -> None:
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_SCRIPT_PATH))

    forbidden_prefixes = ("pickle", "scipy")
    torch_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import {alias.name!r}"
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import {mod!r}"
            if mod == "torch":
                for alias in node.names:
                    assert alias.name not in {"load", "save"}, f"Forbidden torch.{alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in {"pickle", "weights_only"}, f"Forbidden name {node.id!r}"
        elif isinstance(node, ast.keyword):
            assert node.arg != "weights_only", "Forbidden weights_only kwarg"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"load", "save"}:
            if isinstance(node.value, ast.Name):
                assert node.value.id not in torch_aliases, f"Forbidden {node.value.id}.{node.attr}"


def test_exp09_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--output-dir" in proc.stdout
    assert "--quick" in proc.stdout


def test_exp09_modular_disjoint_splits_contract() -> None:
    mod = _load_exp09_module()
    from ghost.worlds.modular import ModularArithWorld

    world = ModularArithWorld(p=59, operation="add")
    splits = mod.build_modular_disjoint_splits(world)
    assert splits["train_anchors"].n_anchors == 1740
    assert splits["probe_anchors"].n_anchors == 800
    assert splits["eval_anchors"].n_anchors == 400
    assert splits["ghost_pool_anchors"].n_anchors == 541
    assert splits["geo_anchors"].n_anchors == 240
    assert splits["probe_train_unique_classes"] == 59

    s_tr = set(splits["train_anchors"].anchor_ids.tolist())
    s_pr = set(splits["probe_anchors"].anchor_ids.tolist())
    s_ev = set(splits["eval_anchors"].anchor_ids.tolist())
    s_gp = set(splits["ghost_pool_anchors"].anchor_ids.tolist())
    s_geo = set(splits["geo_anchors"].anchor_ids.tolist())
    assert s_tr.isdisjoint(s_pr)
    assert s_tr.isdisjoint(s_ev)
    assert s_tr.isdisjoint(s_gp)
    assert s_pr.isdisjoint(s_ev)
    assert s_pr.isdisjoint(s_gp)
    assert s_ev.isdisjoint(s_gp)
    assert s_geo.issubset(s_ev)


def test_exp09_pca_2d_and_go_pivot_gate_evaluator() -> None:
    mod = _load_exp09_module()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 8))
    fit = mod.compute_pca_2d(x)
    assert fit["coords"].shape == (12, 2)
    assert len(fit["explained_variance_ratio"]) == 2
    assert 0.0 <= fit["cumulative_2d"] <= 1.0 + 1e-9
    proj = mod.compute_pca_2d(x[:3], mean=fit["mean"], components=fit["components"])
    np.testing.assert_allclose(proj["coords"], fit["coords"][:3], atol=1e-10)

    def _grp(probe_key: str, probe_val: float, rg_val: float, gt_key: str, gt_val: float, ratio: float = 1.0) -> dict[str, Any]:
        return {
            "n_seeds": 5,
            "n_ok": 5,
            "any_collapsed": False,
            "weight_l2_ratio_to_own_corpus_mean": {"mean": ratio},
            "ref_ghost_calibrated_alignment": {"mean": rg_val},
            probe_key: {"mean": probe_val},
            gt_key: {"mean": gt_val},
        }

    fake_eval = {
        "pendulum": {
            "conditions": {
                "random_init": _grp("frozen_probe_r2", 0.2, 0.1, "gt_cal", 0.1),
                "matched": _grp("frozen_probe_r2", 0.95, 0.6, "gt_cal", 0.5, ratio=1.0),
                "swapped": _grp("frozen_probe_r2", 0.5, 0.2, "gt_cal", 0.2),
                "rewired_deg": _grp("frozen_probe_r2", 0.7, 0.3, "gt_cal", 0.25),
                "rewired_er": _grp("frozen_probe_r2", 0.65, 0.28, "gt_cal", 0.22),
                "supervised_oracle": _grp("frozen_probe_r2", 0.99, 0.7, "gt_cal", 0.6),
            }
        },
        "lorenz": {
            "conditions": {
                "random_init": _grp("frozen_probe_r2", 0.2, 0.1, "gt_cal", 0.1),
                "matched": _grp("frozen_probe_r2", 0.95, 0.6, "gt_cal", 0.5, ratio=1.0),
                "swapped": _grp("frozen_probe_r2", 0.5, 0.2, "gt_cal", 0.2),
                "rewired_deg": _grp("frozen_probe_r2", 0.7, 0.3, "gt_cal", 0.25),
                "rewired_er": _grp("frozen_probe_r2", 0.65, 0.28, "gt_cal", 0.22),
                "supervised_oracle": _grp("frozen_probe_r2", 0.99, 0.7, "gt_cal", 0.6),
            }
        },
        "modular": {
            "conditions": {
                "random_init": _grp("frozen_probe_accuracy", 0.02, 0.01, "gt_s1_cal", 0.01),
                "matched": _grp("frozen_probe_accuracy", 0.80, 0.40, "gt_s1_cal", 0.15, ratio=0.95),
                "swapped": _grp("frozen_probe_accuracy", 0.10, 0.02, "gt_s1_cal", 0.02),
                "rewired_deg": _grp("frozen_probe_accuracy", 0.30, 0.10, "gt_s1_cal", 0.05),
                "rewired_er": _grp("frozen_probe_accuracy", 0.28, 0.09, "gt_s1_cal", 0.04),
                "supervised_oracle": _grp("frozen_probe_accuracy", 0.90, 0.60, "gt_s1_cal", 0.20),
            }
        },
    }
    res_go = mod.evaluate_go_pivot_gates(
        fake_eval, roundtrip_verified=True, all_adapters_frozen=True
    )
    assert res_go["overall_go"] is True
    assert res_go["failed_gates"] == []

    # Flip one control so matched loses -> must honestly report overall_go=False.
    fake_eval["modular"]["conditions"]["rewired_deg"] = _grp(
        "frozen_probe_accuracy", 0.85, 0.45, "gt_s1_cal", 0.18
    )
    res_fail = mod.evaluate_go_pivot_gates(
        fake_eval, roundtrip_verified=True, all_adapters_frozen=True
    )
    assert res_fail["overall_go"] is False
    assert "modular.probe_beats_all_controls" in res_fail["failed_gates"]
    assert "modular.ref_ghost_beats_non_random_controls" in res_fail["failed_gates"]


def test_exp09_summary_artifact_schema_if_present() -> None:
    summary_path = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd" / "summary.json"
    if not summary_path.is_file():
        pytest.skip("Full exp09 summary.json has not been generated yet.")

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {tok}")

    payload = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    required_top = {
        "schema_version",
        "mode",
        "trunk_spec",
        "modular_label_smoothing_precheck",
        "data_splits",
        "corpus_training",
        "alignment",
        "svd_reconstruction_ceiling",
        "lobo_ghosts",
        "weight_diffusion",
        "ofat_ood_decay_ablation",
        "visualization_data",
        "go_pivot_evaluation",
    }
    assert required_top.issubset(set(payload.keys()))
    assert payload["data_splits"]["modular"]["disjoint_anchor_sets_verified"] is True
    assert payload["weight_diffusion"]["checkpoint_roundtrip_verified"] is True
    assert payload["weight_diffusion"]["config"]["cond_ood_decay_scale"] == 1.5
    assert payload["ofat_ood_decay_ablation"]["config"]["cond_ood_decay_scale"] is None
    assert payload["trunk_spec"]["trunk_param_count"] == 14496

    for wname in ("pendulum", "lorenz", "modular"):
        conds = payload["weight_diffusion"]["causal_evaluation"][wname]["conditions"]
        assert set(conds.keys()) == {
            "random_init",
            "matched",
            "swapped",
            "rewired_deg",
            "rewired_er",
            "supervised_oracle",
        }
        ofat_conds = payload["ofat_ood_decay_ablation"]["causal_evaluation"][wname]["conditions"]
        assert set(ofat_conds.keys()) == {"matched", "swapped", "rewired_deg", "rewired_er"}
        for cname in ("matched", "swapped", "rewired_deg", "rewired_er"):
            assert "ood_diagnostics" in conds[cname]
            assert "ood_diagnostics" in ofat_conds[cname]
            assert ofat_conds[cname]["ood_diagnostics"]["ood_gate"] == 1.0
