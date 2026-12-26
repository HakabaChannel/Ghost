"""Unit, Contract, Gate, Notebook Schema, E2E Quick Smoke & Atomic Resume tests for Phase U-3B."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.core import AnchorSet, assert_disjoint_anchor_sets

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP12_U3B_SCRIPT = REPO_ROOT / "experiments" / "exp12_u3_5world_wd.py"
EXP12_U3B_NOTEBOOK = REPO_ROOT / "notebooks" / "exp12_u3_5world_wd_colab.ipynb"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp12_u3b_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_exp12_u3_5world_wd_mod", str(EXP12_U3B_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_all_pass_gate_inputs() -> dict[str, Any]:
    """Build synthetic gate inputs that pass every single U3B-G1..G5 check cleanly."""
    return {
        "ast_check": {"bare_assert_count": 0, "inv1_violations": [], "inv1_pass": True, "pass": True},
        "trainable_param_count": 50_176,
        "corpus_summary": {
            "all_frozen_exact": True,
            "per_universe": {
                "pendulum": {
                    "mean_val_r2": 0.99,
                    "mean_probe_r2": 0.98,
                    "any_collapsed": False,
                    "all_oracle_gt_random": True,
                },
                "lorenz": {
                    "mean_val_r2": 0.99,
                    "mean_probe_r2": 0.97,
                    "any_collapsed": False,
                    "all_oracle_gt_random": True,
                },
                "maze": {
                    "mean_val_r2": 0.93,
                    "mean_probe_r2": 0.91,
                    "any_collapsed": False,
                    "all_oracle_gt_random": True,
                },
                "modular": {
                    "mean_val_acc": 0.99,
                    "mean_f_top5": 0.72,
                    "mean_probe_acc": 0.95,
                    "any_collapsed": False,
                    "all_oracle_gt_random": True,
                },
                "dyck": {
                    "mean_exact_match": 0.96,
                    "mean_slot_acc": 0.99,
                    "any_collapsed": False,
                    "all_oracle_gt_random": True,
                },
            },
        },
        "test_summary": {"all_frozen_exact": True},
        "teacher_roundtrip": {
            "is_v3_format": True,
            "config_matched": True,
            "max_abs_diff": 0.0,
        },
        "causal_eval": {
            "all_finite": True,
            "zero_grad_verified": True,
            "win_counts": {
                "matched_gt_random_init": 5,
                "matched_gt_swapped": 5,
                "matched_gt_rewired_deg": 4,
                "matched_gt_rewired_er": 5,
            },
        },
        "ofat_norm": {
            "completed": True,
            "all_finite": True,
            "modes": {
                "norm_decoupled_group": {
                    "direction_l2_ratio": 1.0001,
                    "explained_variance_ratio": 0.965,
                    "min_retention_ratio": 0.97,
                }
            },
        },
        "ofat_ood_decay": {"in_domain_max_abs_diff": 0.0, "all_finite": True},
        "ofat_cfg": {"completed": True, "all_finite": True},
        "reflow": {
            "teacher_five_universe_mean_probe_metric": 0.85,
            "all_steps_finite": True,
            "all_steps_zero_grad_verified": True,
            "all_steps_repro_exact": True,
            "student_checkpoint_roundtrip": {
                "is_v3_format": True,
                "config_matched": True,
                "max_abs_diff": 0.0,
            },
            "student_steps_eval": {
                "step_4": {
                    "retention_vs_teacher_mean": 0.95,
                    "all_finite": True,
                    "zero_grad_verified": True,
                    "pure_ode_speedup_ratio": 6.5,
                }
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Fast Unit & Contract Tests (not slow)
# ---------------------------------------------------------------------------


def test_ast_zero_bare_asserts_no_pickle_and_artifacts_guard() -> None:
    src = EXP12_U3B_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP12_U3B_SCRIPT))

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert statement(s) at lines {bare_asserts}"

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
                raise AssertionError(f"Forbidden torch.{node.attr} call in {EXP12_U3B_SCRIPT}")

    mod = _load_exp12_u3b_module()
    assert mod._run_ast_self_check()["pass"] is True

    # Artifacts output guard rejects by default and allows only with explicit flag.
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(Path("artifacts/exp12_u3_5world_wd"))
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir("/content/drive/MyDrive/Ghost/artifacts/exp12_u3_5world_wd")

    allowed = mod.validate_output_dir(
        Path("artifacts/exp12_u3_5world_wd"), allow_artifacts_output=True
    )
    assert allowed == Path("artifacts/exp12_u3_5world_wd")
    safe_tmp = mod.validate_output_dir("/tmp/exp12_u3_5world_wd_test")
    assert safe_tmp == Path("/tmp/exp12_u3_5world_wd_test")


def test_5_universe_splits_disjointness_seed_separation_and_overlap_audit() -> None:
    mod = _load_exp12_u3b_module()

    # Seed separation between full/quick corpus and test seeds.
    assert set(mod.CORPUS_SEEDS_FULL).isdisjoint(set(mod.TEST_SEEDS_FULL))
    assert set(mod.CORPUS_SEEDS_QUICK).isdisjoint(set(mod.TEST_SEEDS_QUICK))
    assert len(mod.CORPUS_SEEDS_FULL) == 12
    assert len(mod.TEST_SEEDS_FULL) == 3

    # Verify strict 4-way disjointness for all 5 universes across corpus & test seeds.
    corpus_ghost_anchors: dict[str, list[AnchorSet]] = {u: [] for u in mod.UNIVERSE_ORDER}
    test_ghost_anchors: dict[str, list[AnchorSet]] = {u: [] for u in mod.UNIVERSE_ORDER}

    for u in mod.UNIVERSE_ORDER:
        sp_c = mod.build_splits_for_universe(u, seed=0)
        sp_t = mod.build_splits_for_universe(u, seed=100)
        for sp in (sp_c, sp_t):
            assert_disjoint_anchor_sets(
                {
                    "train": sp.train_anchors,
                    "probe_train": sp.probe_anchors,
                    "eval": sp.eval_anchors,
                    "ghost_pool": sp.ghost_anchors,
                }
            )
        corpus_ghost_anchors[u].append(sp_c.ghost_anchors)
        test_ghost_anchors[u].append(sp_t.ghost_anchors)

    audit = mod.compute_anchor_overlap_audit(test_ghost_anchors, corpus_ghost_anchors)
    assert set(audit["per_universe"].keys()) == set(mod.UNIVERSE_ORDER)
    for u in mod.UNIVERSE_ORDER:
        entry = audit["per_universe"][u]
        assert entry["n_pairs"] == 1
        assert 0.0 <= entry["mean_overlap_ratio"] <= 1.0
        assert entry["min_overlap_ratio"] <= entry["mean_overlap_ratio"] <= entry["max_overlap_ratio"]

    # Deterministic synthetic overlap accuracy test (exact 50% and 0% overlap).
    a_test = AnchorSet(world_id="w", anchor_ids=np.array([0, 1, 2, 3], dtype=np.int64))
    a_c_half = AnchorSet(world_id="w", anchor_ids=np.array([2, 3, 4, 5], dtype=np.int64))
    a_c_zero = AnchorSet(world_id="w", anchor_ids=np.array([6, 7, 8, 9], dtype=np.int64))
    syn_test = {u: [a_test] for u in mod.UNIVERSE_ORDER}
    syn_corpus = {u: [a_c_half, a_c_zero] for u in mod.UNIVERSE_ORDER}
    syn_audit = mod.compute_anchor_overlap_audit(syn_test, syn_corpus)
    for u in mod.UNIVERSE_ORDER:
        assert syn_audit["per_universe"][u]["mean_overlap_ratio"] == pytest.approx(0.25)
        assert syn_audit["per_universe"][u]["max_overlap_ratio"] == pytest.approx(0.50)
        assert syn_audit["per_universe"][u]["min_overlap_ratio"] == pytest.approx(0.0)


def test_preregistered_gates_exact_thresholds_no_relaxation() -> None:
    mod = _load_exp12_u3b_module()
    base = _make_all_pass_gate_inputs()

    res_pass = mod._evaluate_preregistered_gates(**base)
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["n_passed"] == 5
    assert all(v == "PASS" for v in res_pass["gates"].values())

    # Single-factor negative cases proving zero threshold relaxation across all 5 gates.
    mutations: list[tuple[str, Any]] = [
        # U3B-G1 mutations
        ("U3B-G1", lambda d: d["ast_check"].__setitem__("pass", False)),
        ("U3B-G1", lambda d: d.__setitem__("trainable_param_count", 55_001)),
        ("U3B-G1", lambda d: d["corpus_summary"].__setitem__("all_frozen_exact", False)),
        ("U3B-G1", lambda d: d["teacher_roundtrip"].__setitem__("max_abs_diff", 1e-6)),
        ("U3B-G1", lambda d: d["reflow"]["student_checkpoint_roundtrip"].__setitem__("max_abs_diff", 1e-7)),
        # U3B-G2 mutations
        ("U3B-G2", lambda d: d["corpus_summary"]["per_universe"]["maze"].__setitem__("mean_val_r2", 0.899)),
        ("U3B-G2", lambda d: d["corpus_summary"]["per_universe"]["modular"].__setitem__("mean_f_top5", 0.649)),
        ("U3B-G2", lambda d: d["corpus_summary"]["per_universe"]["dyck"].__setitem__("mean_exact_match", 0.799)),
        ("U3B-G2", lambda d: d["corpus_summary"]["per_universe"]["pendulum"].__setitem__("any_collapsed", True)),
        # U3B-G3 mutations
        ("U3B-G3", lambda d: d["ofat_norm"]["modes"]["norm_decoupled_group"].__setitem__("direction_l2_ratio", 1.051)),
        ("U3B-G3", lambda d: d["ofat_norm"]["modes"]["norm_decoupled_group"].__setitem__("explained_variance_ratio", 0.949)),
        ("U3B-G3", lambda d: d["ofat_norm"]["modes"]["norm_decoupled_group"].__setitem__("min_retention_ratio", 0.899)),
        # U3B-G4 mutations
        ("U3B-G4", lambda d: d["causal_eval"]["win_counts"].__setitem__("matched_gt_random_init", 4)),
        ("U3B-G4", lambda d: d["causal_eval"]["win_counts"].__setitem__("matched_gt_swapped", 3)),
        ("U3B-G4", lambda d: d["causal_eval"]["win_counts"].__setitem__("matched_gt_rewired_deg", 3)),
        ("U3B-G4", lambda d: d["causal_eval"]["win_counts"].__setitem__("matched_gt_rewired_er", 3)),
        # U3B-G5 mutations
        ("U3B-G5", lambda d: d["ofat_ood_decay"].__setitem__("in_domain_max_abs_diff", 1e-7)),
        ("U3B-G5", lambda d: d["reflow"]["student_steps_eval"]["step_4"].__setitem__("retention_vs_teacher_mean", 0.899)),
        ("U3B-G5", lambda d: d["reflow"]["student_steps_eval"]["step_4"].__setitem__("pure_ode_speedup_ratio", 1.5)),
        ("U3B-G5", lambda d: d["ofat_cfg"].__setitem__("completed", False)),
    ]

    for target_gate, mutate_fn in mutations:
        mutated = copy.deepcopy(base)
        mutate_fn(mutated)
        res = mod._evaluate_preregistered_gates(**mutated)
        assert res["gates"][target_gate] == "FAIL", f"{target_gate} unexpectedly passed after mutation"
        assert res["n_passed"] == 4
        assert res["overall_status"] == "PARTIAL"

    # All-FAIL case
    all_bad = copy.deepcopy(base)
    all_bad["ast_check"]["pass"] = False
    all_bad["corpus_summary"]["per_universe"]["dyck"]["mean_slot_acc"] = 0.90
    all_bad["ofat_norm"]["modes"]["norm_decoupled_group"]["min_retention_ratio"] = 0.50
    all_bad["causal_eval"]["win_counts"]["matched_gt_random_init"] = 0
    all_bad["ofat_ood_decay"]["in_domain_max_abs_diff"] = 0.1
    res_fail = mod._evaluate_preregistered_gates(**all_bad)
    assert res_fail["n_passed"] == 0
    assert res_fail["overall_status"] == "FAIL"


def test_colab_notebook_valid_schema_and_flags() -> None:
    raw_text = EXP12_U3B_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(raw_text, parse_constant=_reject_json_constant)

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int)
    assert isinstance(nb.get("metadata"), dict)

    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 5

    cell_ids = [c.get("id") for c in cells]
    assert all(isinstance(cid, str) and cid.strip() for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids), "Cell IDs must be unique"

    for cell in code_cells:
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        assert isinstance(cell.get("source"), list)

    combined_code = "\n".join("".join(c["source"]) for c in code_cells)
    for required_token in (
        "experiments/exp12_u3_5world_wd.py",
        "--bf16",
        "--resume",
        "--quick",
        "--device",
        "tests/test_u3_lora_and_wd.py",
        "tests/test_u3b_5world_wd.py",
        "exp12_u3_5world_wd_summary.zip",
    ):
        assert required_token in combined_code, f"Missing {required_token!r} in Colab notebook"

    assert "pickle" not in combined_code.lower()
    secret_patterns = [
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"ghp_[0-9A-Za-z]{20,}",
        r"sk-[0-9A-Za-z]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"BEGIN\s+(RSA\s+)?PRIVATE\s+KEY",
    ]
    for pat in secret_patterns:
        assert re.search(pat, raw_text) is None


# ---------------------------------------------------------------------------
# 2. Slow E2E Quick Smoke & Atomic Resume Tests (@pytest.mark.slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_e2e_quick_smoke_and_atomic_resume(tmp_path: Path) -> None:
    # A. Full --quick run from scratch
    fresh_dir = tmp_path / "fresh_quick"
    cmd_fresh = [
        sys.executable,
        str(EXP12_U3B_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--output-dir",
        str(fresh_dir),
    ]
    proc_fresh = subprocess.run(cmd_fresh, capture_output=True, text=True, check=False)
    assert proc_fresh.returncode == 0, f"Fresh --quick failed:\n{proc_fresh.stdout}\n{proc_fresh.stderr}"

    summary_path = fresh_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)

    assert summary["schema_version"] == "exp12_u3_5world_wd.v1"
    assert summary["mode"] == "quick"
    assert summary["trainable_param_count"] == 50_176
    assert summary["n_layer_groups"] == 13
    assert summary["corpus_summary"]["n_total_trunks"] == 10
    assert summary["test_targets_summary"]["n_total_trunks"] == 5

    # All 5 universes x 6 conditions present
    ce = summary["causal_evaluation"]
    assert set(ce["per_universe"].keys()) == {"pendulum", "lorenz", "maze", "modular", "dyck"}
    for u, u_data in ce["per_universe"].items():
        assert set(u_data["conditions"].keys()) == {
            "random_init",
            "matched",
            "swapped",
            "rewired_deg",
            "rewired_er",
            "supervised_oracle",
        }, f"Missing condition keys for {u}"

    # All 3 OFAT ablations & Reflow 4/2/1-step
    assert set(summary["ofat_normalization"]["modes"].keys()) == {
        "coord_zscore",
        "layer_group_rms",
        "norm_decoupled_group",
    }
    assert summary["ofat_cond_ood_decay"]["in_domain_max_abs_diff"] == 0.0
    assert summary["ofat_clamped_cfg"]["completed"] is True
    assert set(summary["reflow_distillation"]["student_steps_eval"].keys()) == {
        "step_4",
        "step_2",
        "step_1",
    }

    # v3 safetensors exact roundtrip & U3B-G1 PASS
    assert summary["weight_diffusion"]["teacher_checkpoint_roundtrip"]["is_v3_format"] is True
    assert summary["weight_diffusion"]["teacher_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert summary["reflow_distillation"]["student_checkpoint_roundtrip"]["is_v3_format"] is True
    assert summary["reflow_distillation"]["student_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert summary["gate_evaluation"]["gates"]["U3B-G1"] == "PASS"

    # B. Interrupt after 3 corpus trunks, then --resume to completion
    resume_dir = tmp_path / "resume_quick"
    cmd_stop = [
        sys.executable,
        str(EXP12_U3B_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--output-dir",
        str(resume_dir),
        "--stop-after-corpus-trunks",
        "3",
    ]
    proc_stop = subprocess.run(cmd_stop, capture_output=True, text=True, check=False)
    assert proc_stop.returncode == 0, f"Stop-early failed:\n{proc_stop.stdout}\n{proc_stop.stderr}"
    assert not (resume_dir / "summary.json").exists()
    partial = json.loads((resume_dir / "checkpoints" / "partial_progress.json").read_text(encoding="utf-8"))
    assert partial["status"] == "stopped_early"
    assert partial["completed_corpus_trunks"] == 3
    assert len(partial["trained_corpus_stems"]) == 3

    cmd_resume = [
        sys.executable,
        str(EXP12_U3B_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--resume",
        "--output-dir",
        str(resume_dir),
    ]
    proc_resume = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
    assert proc_resume.returncode == 0, f"Resume failed:\n{proc_resume.stdout}\n{proc_resume.stderr}"

    resumed_summary = json.loads(
        (resume_dir / "summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    rt = resumed_summary["resume_telemetry"]
    assert rt["resume_enabled"] is True
    assert rt["resumed_corpus_count"] == 3
    assert rt["trained_corpus_count"] == 7
    assert rt["resumed_test_count"] == 0
    assert rt["trained_test_count"] == 5
    assert rt["resumed_corpus_stems"] == partial["trained_corpus_stems"]
    assert resumed_summary["corpus_summary"]["n_total_trunks"] == 10
    assert resumed_summary["test_targets_summary"]["n_total_trunks"] == 5
    assert resumed_summary["gate_evaluation"]["gates"]["U3B-G1"] == "PASS"

    # Consistency check: corpus trunk metrics match between fresh and stop->resume runs.
    for u in ("pendulum", "lorenz", "maze", "modular", "dyck"):
        assert (
            resumed_summary["corpus_summary"]["per_universe"][u]["mean_final_lora_l2"]
            == pytest.approx(
                summary["corpus_summary"]["per_universe"][u]["mean_final_lora_l2"],
                abs=1e-5,
            )
        )
