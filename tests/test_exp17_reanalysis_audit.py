"""Contract and statistical audit tests for exp17 CPU Re-Analysis (M1C)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

from ghost.eval.stats_audit import (
    exact_mann_whitney_auroc,
    sample_std_unbiased,
)
from ghost.probe import (
    MicroscopeConfig,
    build_exp17_scenarios,
    load_json_strict,
    run_microscope_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_MICROSCOPE_PATH = REPO_ROOT / "src" / "ghost" / "probe" / "microscope.py"
MICROSCOPE_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_microscope.py"
EXTRACT_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_extract.py"
REAL_SUMMARY_PATH = REPO_ROOT / "artifacts" / "exp17_llm_microscope" / "summary.json"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def microscope_mod() -> Any:
    return _load_module(MICROSCOPE_SCRIPT, "exp17_llm_microscope_m1c_testmod")


@pytest.fixture(scope="module")
def extract_mod() -> Any:
    return _load_module(EXTRACT_SCRIPT, "exp17_llm_extract_m1c_testmod")


# ---------------------------------------------------------------------------
# 1. AST Isolation, Zero Bare Asserts, & CLI / Config Defaults
# ---------------------------------------------------------------------------


def test_m1c_ast_isolation_and_cli_defaults(microscope_mod: Any) -> None:
    forbidden = (
        "torch",
        "transformers",
        "scipy",
        "sklearn",
        "pickle",
        "matplotlib",
        "ghost.worlds",
        "ghost.viz",
    )
    for path in (PROBE_MICROSCOPE_PATH, MICROSCOPE_SCRIPT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert len(bare_asserts) == 0, f"Found bare assert in {path}"
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            for mod in mods:
                assert not any(
                    mod == bad or mod.startswith(bad + ".") for bad in forbidden
                ), f"Forbidden import {mod!r} in {path}"

    # MicroscopeConfig keeps n_permutations=200 default for fast unit tests.
    assert MicroscopeConfig().n_permutations == 200

    # CLI default --n-permutations is 2000 and --layer0-tensor-key is "emb__d0".
    args = microscope_mod.build_arg_parser().parse_args(["--activations-dir", "/tmp/dummy"])
    assert args.n_permutations == 2000
    assert args.layer0_tensor_key == "emb__d0"


# ---------------------------------------------------------------------------
# 2. One-Directional Statistical Audit, CIs, LOSO, Power, FDR & ddof=1
# ---------------------------------------------------------------------------


def test_statistical_audit_one_directional_no_inversion_and_full_schema() -> None:
    scenarios = build_exp17_scenarios(n_anchors=40, quick=True, seed=17000)
    rng = np.random.default_rng(2027)

    acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    ents: dict[str, dict[str, np.ndarray]] = {}
    for sc in scenarios:
        z_surf = rng.normal(size=(sc.n_anchors, 8))
        # Make anomalies have HIGHER CKA (lower neg_linear_cka) and LOWER entropy
        # so pos_output_entropy and neg_linear_cka intentionally fall BELOW 0.5!
        z_deep = (
            z_surf.copy()
            if sc.anomaly_label == 1
            else rng.normal(size=(sc.n_anchors, 8))
        )
        acts[sc.scenario_id] = {}
        ents[sc.scenario_id] = {}
        for bid, dim in (("body_a", 16), ("body_b", 20), ("body_c", 24)):
            w_s = rng.normal(size=(8, dim))
            w_d = rng.normal(size=(8, dim))
            h0 = z_surf @ w_s + rng.normal(0.0, 0.05, size=(sc.n_anchors, dim))
            h50 = (
                0.2 * (z_surf @ w_s)
                + 0.8 * (z_deep @ w_d)
                + rng.normal(0.0, 0.05, size=(sc.n_anchors, dim))
            )
            acts[sc.scenario_id][bid] = {0.0: h0, 50.0: h50}
            ents[sc.scenario_id][bid] = np.full(
                sc.n_anchors,
                0.25 if sc.anomaly_label == 1 else 2.50,
                dtype=np.float64,
            )

    cfg = MicroscopeConfig(
        knn_k=6,
        min_agreement=0.60,
        n_permutations=30,
        preprocess_method="mean_center",
        apply_layer0_mask=True,
        stalk_dim=6,
        n_action_nulls=5,
        ood_k_neighbors=2,
        ood_n_null_rewires=5,
        seed=42,
    )
    res = run_microscope_analysis(
        scenarios,
        acts,
        output_entropies_by_scenario=ents,
        config=cfg,
        strict_scenario_audit=True,
    )

    # Strict finite JSON check.
    encoded = json.dumps(res, allow_nan=False)
    assert len(encoded) > 100

    # Backward-compatible bidirectional baseline keys remain intact.
    anom_sum = res["anomaly_summary"]
    assert "baseline_bidir_linear_cka_auroc" in anom_sum
    assert "baseline_bidir_output_entropy_auroc" in anom_sum
    assert "best_baseline_anomaly_auroc" in anom_sum
    assert anom_sum["baseline_bidir_output_entropy_auroc"] == pytest.approx(1.0, abs=1e-12)

    # Statistical audit checks.
    assert "statistical_audit" in res
    sa = res["statistical_audit"]
    assert set(sa.keys()) == {
        "anomaly_one_directional",
        "commutator_audit",
        "power_analysis",
        "loso_sensitivity",
        "permutation_floor_and_fdr",
        "ddof1_family_stds",
    }

    # 2a. Strictly one-directional AUROC: pos_output_entropy == 0.0 (NOT inverted to 1.0!).
    aod = sa["anomaly_one_directional"]
    ov = aod["overall_12v12"]
    for det_key in (
        "self_atlas_ood_ratio",
        "neg_linear_cka",
        "pos_output_entropy",
        "neg_output_entropy",
        "axis2_neg_struct_z",
    ):
        assert det_key in ov
        det = ov[det_key]
        assert det["n_boot"] == 10000
        assert 0.0 <= det["ci_low"] <= det["auroc"] <= det["ci_high"] <= 1.0
        assert 0.0 < det["p_greater"] <= 1.0
        assert det["method"] == "exact_dp"

    assert ov["pos_output_entropy"]["auroc"] == pytest.approx(0.0, abs=1e-12)
    assert ov["neg_output_entropy"]["auroc"] == pytest.approx(1.0, abs=1e-12)
    assert ov["pos_output_entropy"]["p_greater"] == pytest.approx(1.0, abs=1e-12)

    # Subfamilies present.
    assert set(aod["subfamilies"].keys()) == {
        "anom_hallucination",
        "anom_counterfactual",
        "anom_logic_corrupt",
    }
    for fam_entry in aod["subfamilies"].values():
        assert fam_entry["n_pos"] == 2
        assert fam_entry["n_neg"] == 6

    # Paired diff CIs present.
    pdiff = aod["paired_auroc_diff_ci"]
    assert set(pdiff.keys()) == {"self_atlas_vs_neg_cka", "self_atlas_vs_pos_entropy"}
    for entry in pdiff.values():
        assert entry["ci_low"] <= entry["diff"] <= entry["ci_high"]

    # 2b. Commutator audit.
    ca = sa["commutator_audit"]
    assert set(ca.keys()) == {"all_state_split", "eval_split"}
    for split_key in ("all_state_split", "eval_split"):
        sp = ca[split_key]
        assert "commutator_norm" in sp
        cn = sp["commutator_norm"]
        assert "pos_std_ddof1" in cn and "pos_std_ddof0" in cn
        assert "neg_std_ddof1" in cn and "neg_std_ddof0" in cn
        assert cn["pos_std_ddof1"] >= cn["pos_std_ddof0"]
        assert cn["neg_std_ddof1"] >= cn["neg_std_ddof0"]

    # 2c. Power analysis.
    pa = sa["power_analysis"]
    for k in ("n12_v_n12_auc075", "n12_v_n12_auc085", "n4_v_n12_auc075", "n4_v_n12_auc085"):
        assert k in pa
        assert pa[k]["method"] == "exact_dp"
        assert 0.0 <= pa[k]["power"] <= 1.0

    # 2d. LOSO sensitivity.
    loso = sa["loso_sensitivity"]
    assert loso is not None
    assert loso["n_items"] == 6
    assert loso["most_influential_id"] in loso["per_item"]
    assert "most_influential_detail" in loso

    # 2e. Permutation floor & FDR (n_permutations=30 triggers low budget warning).
    pff = sa["permutation_floor_and_fdr"]
    d_audit = pff["eval_normal_depth_steps"]
    s_audit = pff["eval_normal_scenarios_selected_depth"]
    assert d_audit["permutation_floor"] == pytest.approx(1.0 / 31.0, abs=1e-12)
    assert d_audit["low_permutation_budget_warning"] is True
    assert set(d_audit["p_holm"].keys()) == {"depth_0", "depth_50"}
    assert set(d_audit["p_bh_fdr"].keys()) == {"depth_0", "depth_50"}
    assert s_audit["n_tests"] == 6

    # 2f. ddof=1 family stds match manual calculation.
    dstds = sa["ddof1_family_stds"]
    eval_norm_ratios = [
        res["per_scenario"][sc.scenario_id]["self_atlas_ood_ratio"]
        for sc in scenarios
        if sc.split == "eval_normal"
    ]
    assert dstds["eval_normal"]["self_atlas_ood_ratio"]["std_ddof1"] == pytest.approx(
        sample_std_unbiased(eval_norm_ratios), abs=1e-12
    )
    assert (
        dstds["eval_normal"]["self_atlas_ood_ratio"]["std_ddof1"]
        >= dstds["eval_normal"]["self_atlas_ood_ratio"]["std_ddof0"]
    )


# ---------------------------------------------------------------------------
# 3. --layer0-tensor-key Plumbing & Error Handling
# ---------------------------------------------------------------------------


def test_layer0_tensor_key_plumbing_and_missing_key_error(
    extract_mod: Any,
    microscope_mod: Any,
    tmp_path: Path,
) -> None:
    ext_dir = tmp_path / "layer0_key_test"
    manifest = extract_mod.extract_all(
        output_dir=ext_dir,
        mode="pilot",
        mock_models=True,
        seed=17000,
    )
    act_dir = ext_dir / "activations"

    # Inject an alternative Layer-0 control tensor "emb__d0_query_clause" into every shard.
    rng = np.random.default_rng(777)
    for model_entry in manifest["models"]:
        bid = str(model_entry["body_id"])
        for sc_entry in manifest["scenarios"]:
            sid = str(sc_entry["scenario_id"])
            st_path = act_dir / bid / f"{sid}.safetensors"
            meta_path = act_dir / bid / f"{sid}.json"
            tensors = dict(st_load_file(str(st_path)))
            d0 = tensors["emb__d0"]
            tensors["emb__d0_query_clause"] = (
                d0 * 0.25 + rng.normal(0.0, 1.0, size=d0.shape).astype(d0.dtype)
            )
            st_save_file(tensors, str(st_path))
            meta_obj = load_json_strict(meta_path)
            meta_obj["tensor_keys"] = sorted(tensors.keys())
            meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    # Default emb__d0 run.
    sum_default = microscope_mod.run_microscope_cli(
        activations_dir=act_dir,
        output_dir=tmp_path / "out_default",
        n_permutations=15,
        n_action_nulls=5,
        ood_n_null_rewires=5,
        layer0_tensor_key="emb__d0",
    )
    assert sum_default["extraction_metadata"]["layer0_tensor_key"] == "emb__d0"

    # Alternate --layer0-tensor-key via Python API and CLI subprocess.
    out_qc = tmp_path / "out_query_clause"
    proc = subprocess.run(
        [
            sys.executable,
            str(MICROSCOPE_SCRIPT),
            "--activations-dir",
            str(act_dir),
            "--output-dir",
            str(out_qc),
            "--n-permutations",
            "15",
            "--n-action-nulls",
            "5",
            "--ood-n-null-rewires",
            "5",
            "--layer0-tensor-key",
            "emb__d0_query_clause",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
    sum_qc = load_json_strict(out_qc / "summary.json")
    assert sum_qc["extraction_metadata"]["layer0_tensor_key"] == "emb__d0_query_clause"

    # Switching Layer-0 tensor alters Layer-0 retention & surface-controlled CAL.
    sc0_id = manifest["scenarios"][0]["scenario_id"]
    ret_def = sum_default["pilot_diagnostics"]["per_scenario"][sc0_id][
        "novel_edge_retention_ratio"
    ]
    ret_qc = sum_qc["pilot_diagnostics"]["per_scenario"][sc0_id][
        "novel_edge_retention_ratio"
    ]
    assert not math.isclose(ret_def, ret_qc, rel_tol=1e-9, abs_tol=1e-9)

    # Missing layer0_tensor_key must raise ValueError.
    with pytest.raises(ValueError, match="Missing depth tensor 'emb__d0_missing'"):
        microscope_mod.run_microscope_cli(
            activations_dir=act_dir,
            output_dir=tmp_path / "out_missing",
            n_permutations=15,
            n_action_nulls=5,
            ood_n_null_rewires=5,
            layer0_tensor_key="emb__d0_missing",
        )


# ---------------------------------------------------------------------------
# 4. Real Frozen-Shard Summary Cross-Check (runs when artifacts summary exists)
# ---------------------------------------------------------------------------


def test_real_frozen_summary_statistical_audit_consistency() -> None:
    if not REAL_SUMMARY_PATH.is_file():
        pytest.skip("artifacts/exp17_llm_microscope/summary.json not present")
    summary = load_json_strict(REAL_SUMMARY_PATH)
    if "statistical_audit" not in summary:
        pytest.skip("summary.json has not been updated with M1C statistical_audit yet")

    assert summary["config"]["n_permutations"] >= 2000
    sa = summary["statistical_audit"]

    pff = sa["permutation_floor_and_fdr"]
    assert pff["eval_normal_depth_steps"]["n_permutations"] >= 2000
    assert pff["eval_normal_depth_steps"]["low_permutation_budget_warning"] is False
    assert pff["eval_normal_scenarios_selected_depth"]["low_permutation_budget_warning"] is False

    ov = sa["anomaly_one_directional"]["overall_12v12"]
    assert ov["n_pos"] == 12 and ov["n_neg"] == 12
    sa_det = ov["self_atlas_ood_ratio"]
    assert sa_det["auroc"] == pytest.approx(0.7638888888888888, abs=1e-12)
    assert sa_det["p_greater"] == pytest.approx(
        exact_mann_whitney_auroc(
            [
                v["self_atlas_ood_ratio"]
                for v in summary["per_scenario"].values()
                if v["split"] == "eval_anomaly"
            ],
            [
                v["self_atlas_ood_ratio"]
                for v in summary["per_scenario"].values()
                if v["split"] == "eval_normal"
            ],
            alternative="greater",
        )["p_greater"],
        abs=1e-12,
    )

    # Verify turntable_d24 LOSO outlier exposure matches direct recomputation.
    loso = sa["loso_sensitivity"]
    assert loso["most_influential_id"] == "eval_noncomm_turntable_d24"
    tt = loso["eval_noncomm_turntable_d24"]
    assert tt["excluded_auroc"] == pytest.approx(0.8333333333333334, abs=1e-12)
    assert tt["p_greater"] < 0.005
