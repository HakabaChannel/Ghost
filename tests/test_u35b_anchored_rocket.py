"""Unit, AST, Contract, Gate, Notebook Schema & Slow E2E/Resume tests for Phase U-3.5 Batch U3.5-B."""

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
EXP13_B_SCRIPT = REPO_ROOT / "experiments" / "exp13_u35_anchored_rocket.py"
EXP13_B_NOTEBOOK = REPO_ROOT / "notebooks" / "exp13_u35_anchored_rocket_colab.ipynb"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp13_b_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_exp13_u35_anchored_rocket_mod", str(EXP13_B_SCRIPT)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_all_pass_u35b_gate_inputs() -> dict[str, Any]:
    universes = ("pendulum", "lorenz", "maze", "modular", "dyck")
    inits = (
        "reflow_4step_matched",
        "reflow_1step_matched",
        "matched_l2_random",
        "rewired_deg",
        "zero_init",
    )

    corpus_per_u: dict[str, Any] = {
        "pendulum": {"mean_direct_metric": 0.99, "any_collapsed": False},
        "lorenz": {"mean_direct_metric": 0.99, "any_collapsed": False},
        "maze": {"mean_direct_metric": 0.92, "any_collapsed": False},
        "modular": {"mean_direct_metric": 0.98, "mean_f_top5": 0.65, "any_collapsed": False},
        "dyck": {"mean_direct_metric": 0.95, "mean_slot_acc": 0.99, "any_collapsed": False},
    }

    stage1_primary = {
        "corpus_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
            "all_oracle_gt_random": True,
            "per_universe": corpus_per_u,
        },
        "all_trunks_summary": {
            "all_finite": True,
            "all_frozen_exact": True,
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
        "causal_evaluation": {
            "all_finite": True,
            "zero_grad_verified": True,
            "five_universe_means": {"matched_direct": 0.52, "matched_probe": 0.72},
            "direct_win_counts": {
                "matched_gt_random_init": 5,
                "matched_gt_swapped": 4,
                "matched_gt_rewired_deg": 4,
                "matched_gt_rewired_er": 5,
                "total_wins": 18,
                "total_comparisons": 20,
            },
            "probe_win_counts": {
                "matched_gt_random_init": 5,
                "matched_gt_swapped": 5,
                "matched_gt_rewired_deg": 4,
                "matched_gt_rewired_er": 5,
                "total_wins": 19,
                "total_comparisons": 20,
            },
        },
        "ofat_cond_ood_decay": {
            "in_domain_max_abs_diff": 0.0,
            "in_domain_bit_invariant": True,
            "all_finite": True,
        },
        "reflow": {
            "teacher_five_universe_mean_direct_metric": 0.52,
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
                    "retention_vs_teacher_direct_mean": 0.96,
                    "pure_ode_speedup_ratio": 16.5,
                },
                "step_2": {
                    "retention_vs_teacher_direct_mean": 0.93,
                    "pure_ode_speedup_ratio": 32.0,
                },
                "step_1": {
                    "retention_vs_teacher_direct_mean": 0.91,
                    "pure_ode_speedup_ratio": 60.0,
                },
            },
        },
    }

    stage3_head_ofat = {
        "modes": {
            "free_head": {
                "solo_summary": {"all_finite": True, "all_frozen_exact": True},
                "interpolation": {"all_finite": True},
                "wd_causal": {
                    "all_finite": True,
                    "five_universe_means": {"matched_direct": -0.20},
                },
            },
            "anchored_qr": {
                "solo_summary": {"all_finite": True, "all_frozen_exact": True},
                "interpolation": {"all_finite": True},
                "wd_causal": {
                    "all_finite": True,
                    "five_universe_means": {"matched_direct": 0.42},
                },
            },
            "anchored_harmonic": {
                "solo_summary": {"all_finite": True, "all_frozen_exact": True},
                "interpolation": {"all_finite": True},
                "wd_causal": {
                    "all_finite": True,
                    "five_universe_means": {"matched_direct": 0.50},
                },
            },
        }
    }

    t2a_per_u: dict[str, Any] = {}
    t2b_per_u: dict[str, Any] = {}
    for u in universes:
        t2a_per_u[u] = {
            "all_finite": True,
            "max_frozen_non_lora_diff": 0.0,
            "all_head_fingerprints_unchanged": True,
            "any_collapsed": False,
            "reflow_4step_step0_direct": 0.20,
            "reflow_4step_final_direct": 0.28 if u == "dyck" else 0.19,
            "reflow_4step_step0_probe": 0.30,
            "reflow_4step_final_probe": 0.45 if u == "dyck" else 0.30,
            "matched_l2_random_final_direct": 0.08,
            "matched_l2_random_final_probe": 0.15,
            "rewired_deg_final_direct": 0.10,
            "rewired_deg_final_probe": 0.18,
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
                "reflow4_gain_step0_to_final": 0.25 if u == "dyck" else 0.12,
                "reflow1_gain_step0_to_final": 0.20 if u == "dyck" else 0.10,
                "mid_reflow4_minus_matched_l2_random": 0.10,
                "mid_reflow4_minus_rewired_deg": 0.09,
                "final_reflow4_minus_matched_l2_random": 0.08,
                "final_reflow4_minus_rewired_deg": 0.07,
                "mid_reflow1_minus_matched_l2_random": 0.08,
                "mid_reflow1_minus_rewired_deg": 0.07,
                "final_reflow1_minus_matched_l2_random": 0.06,
                "final_reflow1_minus_rewired_deg": 0.05,
            },
        }

    stage4_rocket = {
        "track2a_labelless_sculpt": {
            "per_universe": t2a_per_u,
            "anchor_weight_ofat": {
                "regression_drop_w0": 0.30,
                "regression_drop_w2": 0.03,
                "regression_drop_reduction_ratio": 0.90,
                "by_weight": {
                    "0.00": {
                        "all_finite": True,
                        "max_frozen_non_lora_diff": 0.0,
                        "all_head_fingerprints_unchanged": True,
                    },
                    "2.00": {
                        "all_finite": True,
                        "max_frozen_non_lora_diff": 0.0,
                        "all_head_fingerprints_unchanged": True,
                    },
                },
            },
        },
        "track2b_supervised_ttt": {
            "per_universe": t2b_per_u,
        },
    }

    return {
        "ast_check": {"bare_assert_count": 0, "inv1_violations": [], "inv1_pass": True, "pass": True},
        "trainable_param_count": 50_176,
        "n_layer_groups": 13,
        "stage1_primary": stage1_primary,
        "stage2_wd_reflow": stage2_wd_reflow,
        "stage3_head_ofat": stage3_head_ofat,
        "stage4_rocket": stage4_rocket,
    }


# ---------------------------------------------------------------------------
# 1. AST Static Checks (Zero bare assert, no pickle, no torch.load/torch.save)
# ---------------------------------------------------------------------------


def test_exp13_u35b_ast_static_checks() -> None:
    src = EXP13_B_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP13_B_SCRIPT))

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
                raise AssertionError(f"Forbidden torch.{node.attr} in {EXP13_B_SCRIPT.name}")

    mod = _load_exp13_b_module()
    assert mod._run_ast_self_check()["pass"] is True


# ---------------------------------------------------------------------------
# 2. validate_output_dir Path Guard & Domain-Agnostic anchored_scale Tests
# ---------------------------------------------------------------------------


def test_validate_output_dir_and_anchored_scale() -> None:
    mod = _load_exp13_b_module()

    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir(Path("artifacts/exp13_u35_anchored_rocket"))
    with pytest.raises(ValueError, match="artifacts"):
        mod.validate_output_dir("/content/drive/MyDrive/Ghost/artifacts/exp13_u35_anchored_rocket")

    assert mod.validate_output_dir(
        Path("artifacts/exp13_u35_anchored_rocket"), allow_artifacts_output=True
    ) == Path("artifacts/exp13_u35_anchored_rocket")
    assert mod.validate_output_dir("/tmp/exp13_u35_anchored_rocket") == Path(
        "/tmp/exp13_u35_anchored_rocket"
    )

    # Domain-agnostic shape-ratio scale rule: out <= lat -> 1.0, out > lat -> 2.0
    assert mod.anchored_scale(3, 32) == 1.0
    assert mod.anchored_scale(8, 32) == 1.0
    assert mod.anchored_scale(24, 32) == 1.0
    assert mod.anchored_scale(32, 32) == 1.0
    assert mod.anchored_scale(33, 32) == 2.0
    assert mod.anchored_scale(59, 32) == 2.0

    for bad_out, bad_lat in ((0, 32), (32, 0), (-1, 32), (32, -5), (True, 32), (32, False)):
        with pytest.raises(ValueError):
            mod.anchored_scale(bad_out, bad_lat)


# ---------------------------------------------------------------------------
# 3. Synthetic evaluate_u35b_gates Tests (All-PASS + Per-Gate FAIL Mutations)
# ---------------------------------------------------------------------------


def test_evaluate_u35b_gates_all_pass_and_per_gate_mutations() -> None:
    mod = _load_exp13_b_module()
    base = _make_all_pass_u35b_gate_inputs()

    res_pass = mod.evaluate_u35b_gates(**base)
    assert res_pass["overall_status"] == "PASS"
    assert res_pass["n_passed"] == 6
    assert res_pass["n_total"] == 6
    assert all(v == "PASS" for v in res_pass["gates"].values())

    mutations: list[tuple[str, Any]] = [
        # U35B-G1
        ("U35B-G1", lambda d: d["ast_check"].__setitem__("bare_assert_count", 1)),
        ("U35B-G1", lambda d: d["stage1_primary"]["all_trunks_summary"].__setitem__("all_frozen_exact", False)),
        ("U35B-G1", lambda d: d["stage2_wd_reflow"]["teacher_checkpoint_roundtrip"].__setitem__("max_abs_diff", 1e-6)),
        ("U35B-G1", lambda d: d["stage2_wd_reflow"]["reflow"]["student_checkpoint_roundtrip"].__setitem__("max_abs_diff", 1e-6)),
        ("U35B-G1", lambda d: d["stage2_wd_reflow"]["ofat_cond_ood_decay"].__setitem__("in_domain_max_abs_diff", 1e-7)),
        ("U35B-G1", lambda d: d["stage1_primary"]["all_trunks_summary"].__setitem__("all_oracle_gt_random", False)),
        ("U35B-G1", lambda d: d["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"]["modular"]["inits"]["reflow_4step_matched"].__setitem__("max_frozen_non_lora_diff", 1e-5)),
        # U35B-G2
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["pendulum"].__setitem__("mean_direct_metric", 0.949)),
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["lorenz"].__setitem__("mean_direct_metric", 0.949)),
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["maze"].__setitem__("mean_direct_metric", 0.849)),
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["modular"].__setitem__("mean_f_top5", 0.499)),
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["dyck"].__setitem__("mean_slot_acc", 0.949)),
        ("U35B-G2", lambda d: d["stage1_primary"]["corpus_summary"]["per_universe"]["maze"].__setitem__("any_collapsed", True)),
        # U35B-G3
        ("U35B-G3", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["five_universe_means"].__setitem__("matched_direct", 0.349)),
        ("U35B-G3", lambda d: d["stage3_head_ofat"]["modes"]["free_head"]["wd_causal"]["five_universe_means"].__setitem__("matched_direct", 0.30)),
        ("U35B-G3", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["direct_win_counts"].__setitem__("total_wins", 15)),
        ("U35B-G3", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["direct_win_counts"].__setitem__("matched_gt_swapped", 3)),
        ("U35B-G3", lambda d: d["stage2_wd_reflow"]["causal_evaluation"]["probe_win_counts"].__setitem__("total_wins", 17)),
        # U35B-G4
        ("U35B-G4", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_4"].__setitem__("retention_vs_teacher_direct_mean", 0.899)),
        ("U35B-G4", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_4"].__setitem__("pure_ode_speedup_ratio", 7.99)),
        ("U35B-G4", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_1"].__setitem__("retention_vs_teacher_direct_mean", 0.849)),
        ("U35B-G4", lambda d: d["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_1"].__setitem__("pure_ode_speedup_ratio", 24.99)),
        ("U35B-G4", lambda d: d["stage2_wd_reflow"]["reflow"].__setitem__("all_steps_repro_exact", False)),
        # U35B-G5
        ("U35B-G5", lambda d: d["stage4_rocket"]["track2a_labelless_sculpt"]["anchor_weight_ofat"].__setitem__("regression_drop_w2", 0.16)),
        ("U35B-G5", lambda d: d["stage4_rocket"]["track2a_labelless_sculpt"]["per_universe"]["lorenz"].__setitem__("any_collapsed", True)),
        (
            "U35B-G5",
            lambda d: d["stage4_rocket"]["track2a_labelless_sculpt"]["per_universe"]["dyck"].update(
                {"reflow_4step_final_direct": 0.15, "reflow_4step_final_probe": 0.25}
            ),
        ),
        # U35B-G6
        (
            "U35B-G6",
            lambda d: [
                d["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"][u]["summary_deltas"].update(
                    {
                        "mid_reflow4_minus_matched_l2_random": -0.05,
                        "final_reflow4_minus_matched_l2_random": -0.05,
                        "mid_reflow1_minus_matched_l2_random": -0.05,
                        "final_reflow1_minus_matched_l2_random": -0.05,
                    }
                )
                for u in ("pendulum", "lorenz")
            ],
        ),
        (
            "U35B-G6",
            lambda d: d["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"]["dyck"]["summary_deltas"].update(
                {"reflow4_gain_step0_to_final": 0.09, "reflow1_gain_step0_to_final": 0.08}
            ),
        ),
        (
            "U35B-G6",
            lambda d: d["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"]["modular"]["summary_deltas"].update(
                {
                    "reflow4_gain_step0_to_final": 0.04,
                    "reflow1_gain_step0_to_final": 0.03,
                    "mid_reflow4_minus_matched_l2_random": 0.02,
                    "final_reflow4_minus_matched_l2_random": 0.02,
                    "mid_reflow1_minus_matched_l2_random": 0.02,
                    "final_reflow1_minus_matched_l2_random": 0.02,
                }
            ),
        ),
    ]

    for target_gate, mutate_fn in mutations:
        mutated = copy.deepcopy(base)
        mutate_fn(mutated)
        res = mod.evaluate_u35b_gates(**mutated)
        assert res["gates"][target_gate] == "FAIL", f"{target_gate} unexpectedly passed"
        assert res["n_passed"] == 5
        assert res["overall_status"] == "PARTIAL"

    # All-FAIL scenario
    all_bad = copy.deepcopy(base)
    all_bad["ast_check"]["bare_assert_count"] = 2
    all_bad["stage1_primary"]["corpus_summary"]["per_universe"]["modular"]["mean_f_top5"] = 0.20
    all_bad["stage2_wd_reflow"]["causal_evaluation"]["five_universe_means"]["matched_direct"] = 0.10
    all_bad["stage2_wd_reflow"]["reflow"]["student_steps_eval"]["step_4"]["pure_ode_speedup_ratio"] = 2.0
    all_bad["stage4_rocket"]["track2a_labelless_sculpt"]["anchor_weight_ofat"]["regression_drop_w2"] = 0.30
    all_bad["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"]["dyck"]["summary_deltas"]["reflow4_gain_step0_to_final"] = 0.0
    all_bad["stage4_rocket"]["track2b_supervised_ttt"]["per_universe"]["dyck"]["summary_deltas"]["reflow1_gain_step0_to_final"] = 0.0
    res_fail = mod.evaluate_u35b_gates(**all_bad)
    assert res_fail["n_passed"] == 0
    assert res_fail["overall_status"] == "FAIL"


# ---------------------------------------------------------------------------
# 4. Colab Notebook Schema & Valid Python Syntax Verification
# ---------------------------------------------------------------------------


def test_colab_notebook_schema_flags_and_python_syntax() -> None:
    raw_text = EXP13_B_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(raw_text, parse_constant=_reject_json_constant)

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int)
    assert isinstance(nb.get("metadata"), dict)

    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5

    cell_ids = [c.get("id") for c in cells]
    assert all(isinstance(cid, str) and cid.strip() for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids), "Notebook cell IDs must be unique"

    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None
        src_lines = cell.get("source")
        assert isinstance(src_lines, list)
        code_str = "".join(src_lines)
        # Validate every code cell parses as valid Python syntax via ast.parse
        ast.parse(code_str, filename=f"{EXP13_B_NOTEBOOK.name}:cell_{idx + 1}")

    combined_code = "\n".join("".join(c["source"]) for c in code_cells)
    for required_token in (
        "exp13_u35_anchored_rocket.py",
        "--device",
        "--bf16",
        "--resume",
        "--allow-artifacts-output",
        "--quick",
        "tests/test_u35_anchored_and_ttt.py",
        "tests/test_u35b_anchored_rocket.py",
        "exp13_u35_anchored_rocket_summary.zip",
    ):
        assert required_token in combined_code, f"Missing {required_token!r} in Colab notebook"

    assert "pickle" not in combined_code.lower()
    for pat in (
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"ghp_[0-9A-Za-z]{20,}",
        r"sk-[0-9A-Za-z]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"BEGIN\s+(RSA\s+)?PRIVATE\s+KEY",
    ):
        assert re.search(pat, raw_text) is None


# ---------------------------------------------------------------------------
# 5. Slow E2E --quick CLI + Atomic --resume Subprocess Test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp13_u35b_quick_cli_and_atomic_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp13_u35b_quick"

    # 1. Fresh --quick CLI run
    cmd_fresh = [
        sys.executable,
        str(EXP13_B_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--output-dir",
        str(out_dir),
    ]
    proc_fresh = subprocess.run(cmd_fresh, capture_output=True, text=True, check=False)
    assert proc_fresh.returncode == 0, (
        f"exp13_u35_anchored_rocket --quick failed:\nSTDOUT:\n{proc_fresh.stdout}\nSTDERR:\n{proc_fresh.stderr}"
    )

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )

    assert summary["schema_version"] == "exp13_u35_anchored_rocket.v1"
    assert summary["mode"] == "quick"
    assert summary["trainable_param_count"] == 50_176
    assert summary["n_layer_groups"] == 13
    assert summary["ast_self_check"]["pass"] is True

    # Stage 1 checks
    s1 = summary["stage1_primary"]
    assert s1["corpus_summary"]["n_total_trunks"] == 10
    assert s1["test_targets_summary"]["n_total_trunks"] == 5
    assert s1["all_trunks_summary"]["all_frozen_exact"] is True
    assert s1["all_trunks_summary"]["max_frozen_non_lora_diff"] == 0.0
    assert s1["all_trunks_summary"]["all_finite"] is True

    # Stage 2 checks
    s2 = summary["stage2_wd_reflow"]
    assert s2["teacher_checkpoint_roundtrip"]["is_v3_format"] is True
    assert s2["teacher_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert s2["reflow"]["student_checkpoint_roundtrip"]["is_v3_format"] is True
    assert s2["reflow"]["student_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert s2["ofat_cond_ood_decay"]["in_domain_max_abs_diff"] == 0.0
    assert set(s2["reflow"]["student_steps_eval"].keys()) == {"step_4", "step_2", "step_1"}

    # Stage 3 checks (3-way OFAT)
    s3_modes = summary["stage3_head_ofat"]["modes"]
    assert set(s3_modes.keys()) == {"free_head", "anchored_qr", "anchored_harmonic"}
    assert s3_modes["anchored_qr"]["solo_summary"]["all_frozen_exact"] is True

    # Stage 4 checks (Track 2A + Track 2B frozen invariance)
    s4 = summary["stage4_rocket"]
    for u in ("pendulum", "lorenz", "maze", "modular", "dyck"):
        assert s4["track2a_labelless_sculpt"]["per_universe"][u]["max_frozen_non_lora_diff"] == 0.0
        for init_name in (
            "reflow_4step_matched",
            "reflow_1step_matched",
            "matched_l2_random",
            "rewired_deg",
            "zero_init",
        ):
            assert (
                s4["track2b_supervised_ttt"]["per_universe"][u]["inits"][init_name][
                    "max_frozen_non_lora_diff"
                ]
                == 0.0
            )

    # Gates schema & strict contract checks (note: oracle_gt_random_5_of_5 requires full Modular grokking > 35 quick steps)
    gates = summary["gate_evaluation"]["gates"]
    assert set(gates.keys()) == {"U35B-G1", "U35B-G2", "U35B-G3", "U35B-G4", "U35B-G5", "U35B-G6"}
    assert all(v in ("PASS", "FAIL") for v in gates.values())
    g1_det = summary["gate_evaluation"]["details"]["U35B-G1"]
    for ck in (
        "ast_zero_bare_asserts_and_inv1",
        "canonical_params_and_groups_exact",
        "all_finite_everywhere",
        "primary_anchored_frozen_and_shared_fp",
        "ofat_anchored_qr_frozen_and_shared_fp",
        "stage4_track2a_frozen_exact",
        "stage4_track2b_frozen_exact",
        "teacher_v3_safetensors_roundtrip_exact",
        "student_v3_safetensors_roundtrip_exact",
        "ofat_ood_decay_in_domain_exact",
    ):
        assert g1_det[ck] is True, f"U35B-G1 contract check {ck!r} failed in --quick run"

    # Fresh run trained everything, resumed nothing
    rt_fresh = summary["resume_telemetry"]
    assert rt_fresh["resume_enabled"] is False
    assert rt_fresh["trained_primary_corpus_count"] == 10
    assert rt_fresh["trained_primary_test_count"] == 5
    assert rt_fresh["trained_ofat_count"] == 30
    assert rt_fresh["resumed_primary_corpus_count"] == 0

    # 2. Re-run with --resume on the same out_dir and verify checkpoints were reused
    cmd_resume = [
        sys.executable,
        str(EXP13_B_SCRIPT),
        "--quick",
        "--resume",
        "--device",
        "cpu",
        "--output-dir",
        str(out_dir),
    ]
    proc_resume = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
    assert proc_resume.returncode == 0, (
        f"exp13_u35_anchored_rocket --quick --resume failed:\nSTDOUT:\n{proc_resume.stdout}\nSTDERR:\n{proc_resume.stderr}"
    )

    resumed_summary = json.loads(
        summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    rt_res = resumed_summary["resume_telemetry"]
    assert rt_res["resume_enabled"] is True
    assert rt_res["resumed_primary_corpus_count"] == 10
    assert rt_res["trained_primary_corpus_count"] == 0
    assert rt_res["resumed_primary_test_count"] == 5
    assert rt_res["trained_primary_test_count"] == 0
    assert rt_res["resumed_ofat_count"] == 30
    assert rt_res["trained_ofat_count"] == 0

    # Consistency & frozen/roundtrip preservation after resume
    assert resumed_summary["stage1_primary"]["all_trunks_summary"]["max_frozen_non_lora_diff"] == 0.0
    assert resumed_summary["stage2_wd_reflow"]["teacher_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    assert resumed_summary["stage2_wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["max_abs_diff"] == 0.0
    g1_det_res = resumed_summary["gate_evaluation"]["details"]["U35B-G1"]
    for ck in (
        "ast_zero_bare_asserts_and_inv1",
        "canonical_params_and_groups_exact",
        "all_finite_everywhere",
        "primary_anchored_frozen_and_shared_fp",
        "ofat_anchored_qr_frozen_and_shared_fp",
        "stage4_track2a_frozen_exact",
        "stage4_track2b_frozen_exact",
        "teacher_v3_safetensors_roundtrip_exact",
        "student_v3_safetensors_roundtrip_exact",
        "ofat_ood_decay_in_domain_exact",
    ):
        assert g1_det_res[ck] is True, f"U35B-G1 contract check {ck!r} failed after --resume"

    for u in ("pendulum", "lorenz", "maze", "modular", "dyck"):
        assert (
            resumed_summary["stage1_primary"]["corpus_summary"]["per_universe"][u]["mean_final_lora_l2"]
            == pytest.approx(
                summary["stage1_primary"]["corpus_summary"]["per_universe"][u]["mean_final_lora_l2"],
                abs=1e-5,
            )
        )
