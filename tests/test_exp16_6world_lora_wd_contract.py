"""Contract, AST, 6W Data-Feasibility, Config-Signature OFAT, Gate, Notebook & Slow E2E/Resume tests for Batch 3B-B (exp16)."""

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

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP16_SCRIPT = REPO_ROOT / "experiments" / "exp16_6world_lora_wd.py"
EXP16_NOTEBOOK = REPO_ROOT / "notebooks" / "exp16_6world_lora_wd_colab.ipynb"
EXP16_RUNBOOK = REPO_ROOT / "docs" / "exp16_colab_runbook.md"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp16_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_exp16_6world_lora_wd_mod", str(EXP16_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_all_pass_s3b_summary() -> dict[str, Any]:
    universes = ("pendulum", "lorenz", "maze", "modular", "dyck", "group")
    inits = (
        "reflow_4step_matched",
        "reflow_1step_matched",
        "matched_l2_random",
        "rewired_deg",
        "zero_init",
    )

    corpus_per_u: dict[str, Any] = {
        "pendulum": {"mean_direct_metric": 0.99, "mean_probe_metric": 0.99, "mean_random_probe_metric": 0.10, "any_collapsed": False},
        "lorenz": {"mean_direct_metric": 0.99, "mean_probe_metric": 0.99, "mean_random_probe_metric": 0.10, "any_collapsed": False},
        "maze": {"mean_direct_metric": 0.92, "mean_probe_metric": 0.92, "mean_random_probe_metric": 0.10, "any_collapsed": False},
        "modular": {"mean_direct_metric": 0.98, "mean_probe_metric": 0.98, "mean_random_probe_metric": 0.02, "mean_f_top5": 0.65, "any_collapsed": False},
        "dyck": {"mean_direct_metric": 0.95, "mean_probe_metric": 0.95, "mean_random_probe_metric": 0.05, "mean_slot_acc": 0.99, "any_collapsed": False},
        "group": {"mean_direct_metric": 0.7075, "mean_probe_metric": 0.35, "mean_random_probe_metric": 0.02, "any_collapsed": False},
    }

    stage1_primary = {
        "corpus_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_oracle_gt_random": True,
            "per_universe": corpus_per_u,
        },
        "all_trunks_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_oracle_gt_random": True,
            "per_universe": corpus_per_u,
        },
        "interpolation": {"all_finite": True},
    }

    stage2_wd_reflow = {
        "teacher_checkpoint_roundtrip": {
            "is_v3_format": True,
            "config_matched": True,
            "max_abs_diff": 0.0,
            "exact_roundtrip": True,
        },
        "joint_6w_svd_comparison": {
            "dir_l2_ratio": 1.000001,
            "modes": {
                "norm_decoupled_group": {
                    "min_domain_energy_retention": 0.9018,
                    "mean_domain_energy_retention": 0.9836,
                },
                "coord_zscore": {
                    "min_domain_energy_retention": 0.0730,
                    "mean_domain_energy_retention": 0.7188,
                },
            },
        },
        "causal_evaluation": {
            "all_finite": True,
            "zero_grad_verified": True,
            "six_universe_means": {"matched_direct": 0.52, "matched_probe": 0.58},
            "direct_win_counts": {
                "matched_gt_random_init": 6,
                "matched_gt_swapped": 5,
                "matched_gt_rewired_deg": 5,
                "matched_gt_rewired_er": 5,
                "total_wins": 21,
                "total_comparisons": 24,
            },
            "probe_win_counts": {
                "matched_gt_random_init": 6,
                "matched_gt_swapped": 5,
                "matched_gt_rewired_deg": 5,
                "matched_gt_rewired_er": 6,
                "total_wins": 22,
                "total_comparisons": 24,
            },
        },
        "ofat_cond_ood_decay": {
            "in_domain_max_abs_diff": 0.0,
            "n_in_domain_worlds_checked": 6,
            "in_domain_bit_invariant": True,
            "mean_rewired_ood_gate": 0.01,
            "all_finite": True,
        },
        "reflow": {
            "teacher_six_universe_mean_direct_metric": 0.52,
            "all_steps_finite": True,
            "all_steps_zero_grad_verified": True,
            "all_steps_repro_exact": True,
            "student_checkpoint_roundtrip": {
                "is_v3_format": True,
                "config_matched": True,
                "max_abs_diff": 0.0,
                "exact_roundtrip": True,
            },
            "student_steps_eval": {
                "step_4": {
                    "retention_vs_teacher_direct_mean": 0.94,
                    "pure_ode_speedup_ratio": 15.0,
                },
                "step_2": {
                    "retention_vs_teacher_direct_mean": 0.91,
                    "pure_ode_speedup_ratio": 30.0,
                },
                "step_1": {
                    "retention_vs_teacher_direct_mean": 0.88,
                    "pure_ode_speedup_ratio": 55.0,
                },
            },
        },
    }

    t2a_per_u: dict[str, Any] = {}
    t2b_per_u: dict[str, Any] = {}
    for u in universes:
        t2a_per_u[u] = {
            "all_finite": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_head_fingerprints_unchanged": True,
            "any_collapsed": False,
        }
        t2b_per_u[u] = {
            "inits": {
                name: {
                    "all_finite": True,
                    "max_frozen_non_lora_diff": 0.0,
                    "all_head_fingerprints_unchanged": True,
                }
                for name in inits
            },
            "summary_deltas": {
                "reflow4_gain_step0_to_final": 0.15,
                "reflow1_gain_step0_to_final": 0.12,
                "mid_reflow4_minus_matched_l2_random": 0.08,
                "mid_reflow4_minus_rewired_deg": 0.07,
                "final_reflow4_minus_matched_l2_random": 0.06,
                "final_reflow4_minus_rewired_deg": 0.05,
                "mid_reflow1_minus_matched_l2_random": 0.06,
                "mid_reflow1_minus_rewired_deg": 0.05,
                "final_reflow1_minus_matched_l2_random": 0.04,
                "final_reflow1_minus_rewired_deg": 0.03,
            },
        }

    return {
        "ast_self_check": {
            "bare_assert_count": 0,
            "inv1_violations": [],
            "inv1_pass": True,
            "pass": True,
        },
        "trainable_param_count": 50_176,
        "n_layer_groups": 13,
        "stage1_primary": stage1_primary,
        "stage2_wd_reflow": stage2_wd_reflow,
        "stage3_rocket": {
            "track2a_labelless_sculpt": {"per_universe": t2a_per_u},
            "track2b_supervised_ttt": {"per_universe": t2b_per_u},
        },
    }


# ---------------------------------------------------------------------------
# 1. AST Static Checks (Zero bare assert, no pickle, no torch.save/torch.load)
# ---------------------------------------------------------------------------


def test_exp16_ast_static_checks() -> None:
    src = EXP16_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP16_SCRIPT))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare assert statement(s) at lines {bare_asserts}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle", "Forbidden pickle import"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "pickle", "Forbidden pickle import"
        elif isinstance(node, ast.Attribute) and node.attr in ("load", "save"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.{node.attr} in {EXP16_SCRIPT.name}")

    mod = _load_exp16_module()
    assert mod._run_ast_self_check()["pass"] is True


# ---------------------------------------------------------------------------
# 2. Path Guard, Shape-Ratio Scale & CLI Help Surface
# ---------------------------------------------------------------------------


def test_exp16_output_guard_scale_and_cli_help() -> None:
    mod = _load_exp16_module()

    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(Path("artifacts/exp16_6world_lora_wd"))
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir("/content/drive/MyDrive/Ghost/artifacts/exp16_6world_lora_wd")

    assert mod.validate_output_dir(
        Path("artifacts/exp16_6world_lora_wd"), allow_artifacts_output=True
    ) == Path("artifacts/exp16_6world_lora_wd")
    assert mod.validate_output_dir("/tmp/exp16_6world_lora_wd") == Path("/tmp/exp16_6world_lora_wd")

    assert mod.anchored_scale(3, 32) == 1.0
    assert mod.anchored_scale(32, 32) == 1.0
    assert mod.anchored_scale(59, 32) == 2.0
    assert mod.anchored_scale(160, 32) == 2.0

    proc = subprocess.run(
        [sys.executable, str(EXP16_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    help_text = proc.stdout
    for required_flag in (
        "--output-dir",
        "--allow-artifacts-output",
        "--quick",
        "--device",
        "--bf16",
        "--resume",
        "--workers",
    ):
        assert required_flag in help_text
    assert "--render-only" not in help_text


# ---------------------------------------------------------------------------
# 3. Pre-Colab CPU Data-Feasibility Test Across ALL 6W Full Production Specs
# ---------------------------------------------------------------------------


def test_exp16_full_production_6w_data_feasibility_and_dp_capacity() -> None:
    from ghost.core import assert_disjoint_anchor_sets
    from ghost.worlds import FiniteGroupWorld

    mod = _load_exp16_module()
    assert mod.UNIVERSE_ORDER == ("pendulum", "lorenz", "maze", "modular", "dyck", "group")
    assert len(mod.CORPUS_SEEDS_FULL) == 12
    assert len(mod.TEST_SEEDS_FULL) == 3

    all_seeds = list(mod.CORPUS_SEEDS_FULL) + list(mod.TEST_SEEDS_FULL)
    assert len(all_seeds) == 15  # 6W x 15 = 90 full production trunks (72 corpus + 18 target)

    # Check World #6 DP capacity, string overlap == 0.0, 4-way disjointness, 100% state coverage
    for s in all_seeds:
        params = mod.build_w6_params(seed=s, quick=False)
        assert params.group_family == "dihedral"
        assert params.order_n == 80
        assert params.extra_rot_step == 3
        assert params.seq_len == 16
        assert params.pool_size == 9000

        dp_info = mod.check_dp_word_capacity(params, f"D80_seed{s}")
        assert dp_info["min_words_per_state"] >= dp_info["required_per_state"]

        sp = mod.build_splits_for_universe("group", s, quick=False)
        assert sp.x_train.shape == (6400, 16)
        assert sp.x_probe.shape == (1600, 16)
        assert sp.x_eval.shape == (400, 16)
        assert sp.x_ghost.shape == (160, 16)
        assert sp.extra["n_classes"] == 160
        assert sp.extra["string_overlap_rate"] == 0.0
        assert 160 <= sp.extra["n_ghost_reserve"]
        assert sp.extra["ghost_unique_states"] == 160
        assert sp.extra["probe_unique_classes"] == 160
        assert sp.extra["train_unique_classes"] == 160

        assert_disjoint_anchor_sets(
            {
                "train": sp.train_anchors,
                "probe": sp.probe_anchors,
                "eval": sp.eval_anchors,
                "ghost": sp.ghost_anchors,
            }
        )

    # Also verify 4-way disjointness across all 5 other universes for all 15 full seeds
    for u in ("pendulum", "lorenz", "maze", "modular", "dyck"):
        for s in all_seeds:
            sp = mod.build_splits_for_universe(u, s, quick=False)
            assert_disjoint_anchor_sets(
                {
                    "train": sp.train_anchors,
                    "probe": sp.probe_anchors,
                    "eval": sp.eval_anchors,
                    "ghost": sp.ghost_anchors,
                }
            )
            if u == "modular":
                assert sp.extra["probe_train_unique_classes"] == 59

    # Quick sanity check on FiniteGroupWorld object itself for one seed
    w0 = FiniteGroupWorld(mod.build_w6_params(seed=0, quick=False))
    assert w0.n_total_states == 160
    assert w0.n_ghost_reserve == 160


# ---------------------------------------------------------------------------
# 4. Config-Signature OFAT Mutation Test
# ---------------------------------------------------------------------------


def test_exp16_config_signature_ofat_mutations() -> None:
    mod = _load_exp16_module()
    base_sig = mod.compute_exp16_config_signature(
        universe="group",
        use_bf16=False,
        quick=False,
    )
    assert isinstance(base_sig, str) and len(base_sig) == 64
    assert (
        mod.compute_exp16_config_signature(universe="group", use_bf16=False, quick=False)
        == base_sig
    )

    mutations = [
        {"schema_version": "exp16_6world_lora_wd.v2"},
        {"ckpt_schema_version": "exp16_w6_trunk_ckpt_v2"},
        {"ghost_state_sampling_version": "legacy_bfs_v1"},
        {"use_bf16": True},
        {"quick": True},
        {"w6_order_n": 82},
        {"w6_probe_train": 400},
        {"w6_epochs": 60},
        {"universe": "modular"},
    ]
    for patch in mutations:
        mut_sig = mod.compute_exp16_config_signature(
            universe=patch.get("universe", "group"),
            use_bf16=patch.get("use_bf16", False),
            quick=patch.get("quick", False),
            **{
                k: v
                for k, v in patch.items()
                if k not in ("universe", "use_bf16", "quick")
            },
        )
        assert mut_sig != base_sig, f"Mutation {patch!r} failed to change config_signature!"


# ---------------------------------------------------------------------------
# 5. Pre-Registered Gate Evaluator (S3B-G1..G5) Unit Tests
# ---------------------------------------------------------------------------


def test_exp16_evaluate_s3b_gates_pass_and_boundary_failures() -> None:
    mod = _load_exp16_module()
    base = _make_all_pass_s3b_summary()

    res_pass = mod.evaluate_s3b_gates(base)
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["n_passed"] == 5
    assert res_pass["n_total"] == 5
    assert all(v == "PASS" for v in res_pass["gates"].values())

    mutations: list[tuple[str, Any]] = [
        # S3B-G1
        ("S3B-G1", lambda d: d["stage1_primary"]["all_trunks_summary"].__setitem__("max_frozen_non_lora_diff", 1e-6)),
        ("S3B-G1", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["group"].__setitem__("mean_direct_metric", 0.59)),
        ("S3B-G1", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["group"].__setitem__("mean_probe_metric", 0.19)),
        ("S3B-G1", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["group"].__setitem__("mean_random_probe_metric", 0.08)),
        ("S3B-G1", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["direct_win_counts"].__setitem__("total_wins", 17)),
        ("S3B-G1", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["probe_win_counts"].__setitem__("total_wins", 19)),
        ("S3B-G1", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["six_universe_means"].__setitem__("matched_direct", 0.44)),
        ("S3B-G1", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["six_universe_means"].__setitem__("matched_probe", 0.49)),
        # S3B-G2
        ("S3B-G2", lambda d: d["stage2_wd_reflow"]["joint_6w_svd_comparison"]["modes"]["norm_decoupled_group"].__setitem__("min_domain_energy_retention", 0.849)),
        ("S3B-G2", lambda d: d["stage2_wd_reflow"]["joint_6w_svd_comparison"]["modes"]["coord_zscore"].__setitem__("min_domain_energy_retention", 0.91)),
        ("S3B-G2", lambda d: d["stage2_wd_reflow"]["joint_6w_svd_comparison"].__setitem__("dir_l2_ratio", 1.06)),
        # S3B-G3
        ("S3B-G3", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_1"].__setitem__("retention_vs_teacher_direct_mean", 0.84)),
        ("S3B-G3", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_4"].__setitem__("retention_vs_teacher_direct_mean", 0.89)),
        ("S3B-G3", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_1"].__setitem__("pure_ode_speedup_ratio", 24.9)),
        ("S3B-G3", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_4"].__setitem__("pure_ode_speedup_ratio", 7.9)),
        ("S3B-G3", lambda d: d["stage2_wd_reflow"]["reflow"]["student_checkpoint_roundtrip"].__setitem__("max_abs_diff", 1e-6)),
        # S3B-G4
        ("S3B-G4", lambda d: d["stage2_wd_reflow"]["ofat_cond_ood_decay"].__setitem__("in_domain_max_abs_diff", 1e-7)),
        ("S3B-G4", lambda d: d["stage2_wd_reflow"]["ofat_cond_ood_decay"].__setitem__("n_in_domain_worlds_checked", 5)),
        ("S3B-G4", lambda d: d["stage2_wd_reflow"]["ofat_cond_ood_decay"].__setitem__("mean_rewired_ood_gate", 0.051)),
        # S3B-G5
        (
            "S3B-G5",
            lambda d: [
                d["stage3_rocket"]["track2b_supervised_ttt"]["per_universe"][u]["summary_deltas"].update(
                    {
                        "mid_reflow4_minus_matched_l2_random": -0.02,
                        "final_reflow4_minus_matched_l2_random": -0.02,
                        "mid_reflow1_minus_matched_l2_random": -0.02,
                        "final_reflow1_minus_matched_l2_random": -0.02,
                    }
                )
                for u in ("pendulum", "group")
            ],
        ),
        ("S3B-G5", lambda d: d["stage3_rocket"]["track2a_labelless_sculpt"]["per_universe"]["group"].__setitem__("max_frozen_non_lora_diff", 1e-5)),
        ("S3B-G5", lambda d: d["stage3_rocket"]["track2b_supervised_ttt"]["per_universe"]["group"]["inits"]["reflow_4step_matched"].__setitem__("max_frozen_non_lora_diff", 1e-5)),
    ]

    for target_gate, mutate_fn in mutations:
        mutated = copy.deepcopy(base)
        mutate_fn(mutated)
        res = mod.evaluate_s3b_gates(mutated)
        assert res["gates"][target_gate] == "FAIL", f"{target_gate} unexpectedly passed!"
        assert res["overall_status"] == "PARTIAL"

    # All-FAIL scenario
    all_bad = copy.deepcopy(base)
    all_bad["stage1_primary"]["corpus_summary"]["per_universe"]["group"]["mean_direct_metric"] = 0.20
    all_bad["stage2_wd_reflow"]["joint_6w_svd_comparison"]["dir_l2_ratio"] = 1.20
    all_bad["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_1"]["pure_ode_speedup_ratio"] = 2.0
    all_bad["stage2_wd_reflow"]["ofat_cond_ood_decay"]["mean_rewired_ood_gate"] = 0.50
    all_bad["stage3_rocket"]["track2a_labelless_sculpt"]["per_universe"]["group"]["max_frozen_non_lora_diff"] = 1e-3
    res_fail = mod.evaluate_s3b_gates(all_bad)
    assert res_fail["n_passed"] == 0
    assert res_fail["overall_status"] == "FAIL"


# ---------------------------------------------------------------------------
# 6. Colab Notebook & Runbook CLI Alignment Test
# ---------------------------------------------------------------------------


def test_exp16_colab_notebook_and_runbook_cli_alignment() -> None:
    raw_nb = EXP16_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(raw_nb, parse_constant=_reject_json_constant)
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 5

    cell_ids = [c.get("id") for c in cells]
    assert all(isinstance(cid, str) and cid.strip() for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids)

    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        code_str = "".join(cell["source"])
        ast.parse(code_str, filename=f"{EXP16_NOTEBOOK.name}:cell_{idx + 1}")

    combined_nb = "\n".join("".join(c["source"]) for c in code_cells)
    runbook_txt = EXP16_RUNBOOK.read_text(encoding="utf-8")

    # Verify CLI flags in --help match notebook & runbook
    help_proc = subprocess.run(
        [sys.executable, str(EXP16_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    help_flags = set(re.findall(r"--[a-z0-9-]+", help_proc.stdout))
    assert "--render-only" not in help_flags

    for src_name, txt in (("notebook", combined_nb), ("runbook", runbook_txt)):
        assert "exp16_6world_lora_wd.py" in txt, f"Missing script ref in {src_name}"
        for req_tok in ("--device", "--bf16", "--resume", "--output-dir", "--allow-artifacts-output"):
            assert req_tok in txt, f"Missing {req_tok!r} in {src_name}"
            assert req_tok in help_flags, f"{req_tok!r} not in --help!"
        assert "--render-only" not in txt, f"Forbidden --render-only in {src_name}"

    assert "pickle" not in combined_nb.lower()


# ---------------------------------------------------------------------------
# 7. Slow E2E --quick --device auto --bf16 + --resume Subprocess Test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp16_quick_bf16_and_resume_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp16_quick"

    cmd_fresh = [
        sys.executable,
        str(EXP16_SCRIPT),
        "--quick",
        "--device",
        "auto",
        "--bf16",
        "--output-dir",
        str(out_dir),
    ]
    proc_fresh = subprocess.run(cmd_fresh, capture_output=True, text=True, check=False)
    assert proc_fresh.returncode == 0, (
        f"exp16_6world_lora_wd --quick failed:\nSTDOUT:\n{proc_fresh.stdout}\nSTDERR:\n{proc_fresh.stderr}"
    )

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )

    assert summary["schema_version"] == "exp16_6world_lora_wd.v1"
    assert summary["mode"] == "quick"
    assert summary["universes"] == ["pendulum", "lorenz", "maze", "modular", "dyck", "group"]
    assert summary["trainable_param_count"] == 50_176
    assert summary["n_layer_groups"] == 13
    assert summary["ast_self_check"]["pass"] is True

    # Full 90-trunk spec recorded in metadata; quick executes 12 corpus + 6 target
    fps = summary["full_plan_spec"]
    assert fps["n_corpus_trunks_full"] == 72
    assert fps["n_target_trunks_full"] == 18
    assert fps["n_total_trunks_full"] == 90

    s1 = summary["stage1_primary"]
    assert s1["corpus_summary"]["n_total_trunks"] == 12
    assert s1["test_targets_summary"]["n_total_trunks"] == 6
    assert s1["all_trunks_summary"]["all_frozen_exact"] is True
    assert s1["all_trunks_summary"]["max_frozen_non_lora_diff"] == 0.0
    assert s1["all_trunks_summary"]["all_finite"] is True
    assert s1["corpus_summary"]["per_universe"]["group"]["max_string_overlap_rate"] == 0.0

    # Stage 2 checks
    s2 = summary["stage2_wd_reflow"]
    assert s2["teacher_checkpoint_roundtrip"]["is_v3_format"] is True
    assert s2["teacher_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert s2["reflow"]["student_checkpoint_roundtrip"]["is_v3_format"] is True
    assert s2["reflow"]["student_checkpoint_roundtrip"]["max_abs_diff"] == 0.0

    svd = s2["joint_6w_svd_comparison"]
    assert svd["dir_l2_ratio"] <= 1.05

    ce = s2["causal_evaluation"]
    assert ce["direct_win_counts"]["total_comparisons"] == 24
    assert ce["probe_win_counts"]["total_comparisons"] == 24
    assert ce["all_finite"] is True
    assert ce["zero_grad_verified"] is True

    ood = s2["ofat_cond_ood_decay"]
    assert ood["in_domain_max_abs_diff"] == 0.0
    assert ood["n_in_domain_worlds_checked"] == 6

    # Stage 3 frozen checks
    s3 = summary["stage3_rocket"]
    for u in ("pendulum", "lorenz", "maze", "modular", "dyck", "group"):
        assert s3["track2a_labelless_sculpt"]["per_universe"][u]["max_frozen_non_lora_diff"] == 0.0
        for init_name in (
            "reflow_4step_matched",
            "reflow_1step_matched",
            "matched_l2_random",
            "rewired_deg",
            "zero_init",
        ):
            assert (
                s3["track2b_supervised_ttt"]["per_universe"][u]["inits"][init_name][
                    "max_frozen_non_lora_diff"
                ]
                == 0.0
            )

    # Gates & thresholds persisted
    assert set(summary["gates"].keys()) == {"S3B-G1", "S3B-G2", "S3B-G3", "S3B-G4", "S3B-G5"}
    assert set(summary["gate_thresholds"].keys()) == {"S3B-G1", "S3B-G2", "S3B-G3", "S3B-G4", "S3B-G5"}
    assert summary["overall_status"] in ("PASS", "PARTIAL", "FAIL")

    rt_fresh = summary["resume_telemetry"]
    assert rt_fresh["resume_enabled"] is False
    assert rt_fresh["trained_primary_corpus_count"] == 12
    assert rt_fresh["trained_primary_test_count"] == 6
    assert rt_fresh["resumed_primary_corpus_count"] == 0
    assert rt_fresh["teacher_wd_resumed"] is False
    assert rt_fresh["student_reflow_resumed"] is False

    # Re-run with --resume
    cmd_resume = [
        sys.executable,
        str(EXP16_SCRIPT),
        "--quick",
        "--resume",
        "--device",
        "auto",
        "--bf16",
        "--output-dir",
        str(out_dir),
    ]
    proc_resume = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
    assert proc_resume.returncode == 0, (
        f"exp16_6world_lora_wd --quick --resume failed:\nSTDOUT:\n{proc_resume.stdout}\nSTDERR:\n{proc_resume.stderr}"
    )

    resumed_summary = json.loads(
        summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    rt_res = resumed_summary["resume_telemetry"]
    assert rt_res["resume_enabled"] is True
    assert rt_res["resumed_primary_corpus_count"] == 12
    assert rt_res["trained_primary_corpus_count"] == 0
    assert rt_res["resumed_primary_test_count"] == 6
    assert rt_res["trained_primary_test_count"] == 0
    assert rt_res["teacher_wd_resumed"] is True
    assert rt_res["student_reflow_resumed"] is True

    assert resumed_summary["stage1_primary"]["all_trunks_summary"]["max_frozen_non_lora_diff"] == 0.0
    assert resumed_summary["stage2_wd_reflow"]["teacher_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert resumed_summary["stage2_wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert resumed_summary["stage2_wd_reflow"]["ofat_cond_ood_decay"]["in_domain_max_abs_diff"] == 0.0
