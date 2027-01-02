"""Contract tests for Milestone M3: Stage 2 analyzer & P-6 viewer.

Covers:
1. Static AST hygiene (``INV-1``) on ``experiments/exp17e_confirmatory_analyze.py`` and
   ``src/ghost/viz/exp17e_confirmatory_viewer.py`` (zero ``torch``/``transformers``/``scipy``/
   ``sklearn``/``pickle``, zero ``ghost.worlds``/``ghost.probe`` in viewer, zero bare ``assert``s,
   zero hardcoded model/scenario tokens, ``ghost.viz._common`` reuse, alphabetical ``ghost.viz.__all__``).
2. ``validate_output_dir`` refusal under ``artifacts/`` without ``--allow-artifacts-output``.
3. Pure-NumPy ``stats_audit.py`` enforcement (one-directional AUROC without ``max(AUC, 1-AUC)``,
   95% bootstrap & paired scenario CIs, ``ddof=1`` alongside ``ddof=0``, ``pair_weighted`` &
   ``target_shard`` aggregations, ``leave_one_out_sensitivity`` ``0.25``, ``audit_permutation_floor``
   ``p > 0`` + ``p_holm``/``p_bh_fdr``, ``audit_orthogonal_dof_support``), ``E17E-G1..G5`` gates
   (including ``n_readout_capable >= 1`` guard), and Double Dissociation Branch ``A..E`` +
   ``INDETERMINATE`` + ``INVALID`` + ``UNCONFIRMED_G5_BRANCH_A`` classification.
4. Anti-hardcode synthetic rendering, minimal/empty fallbacks, signed-zero sanitization
   (``-0.000``, ``-0.00``, ``-0.0%`` absent), and ``--render-only`` SHA-256 invariance.
5. End-to-end ``--mock-models --mode quick --run-chat-template-control`` Stage 1A/1B -> Stage 2 ->
   4 PNGs (> 10 KB) + standalone ``report.html`` (marked ``@pytest.mark.slow``).
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.exp17e_confirmatory_analyze as analyze_mod
import experiments.exp17e_confirmatory_run as runner_mod
import ghost.viz as ghost_viz
from experiments.exp17e_scenarios import build_exp17e_scenarios
from ghost.probe.io import load_json_strict
from ghost.viz.exp17e_confirmatory_viewer import (
    main as viewer_main,
    render_all_exp17e_confirmatory_artifacts,
)

ANALYZER_PATH = REPO_ROOT / "experiments" / "exp17e_confirmatory_analyze.py"
VIEWER_PATH = REPO_ROOT / "src" / "ghost" / "viz" / "exp17e_confirmatory_viewer.py"

ANALYZER_FORBIDDEN_IMPORTS = ("torch", "transformers", "scipy", "sklearn", "pickle")
VIEWER_FORBIDDEN_IMPORTS = (
    "ghost.worlds",
    "ghost.probe",
    "scipy",
    "sklearn",
    "pickle",
    "torch",
    "transformers",
)
FORBIDDEN_HARDCODE_TOKENS = ("qwen", "mamba", "smollm", "e17e_nc_", "e17e_cm_", "eval_noncomm_")

EXPECTED_PNGS = (
    "01_base_vs_instruct_readout_and_controls.png",
    "02_double_dissociation_and_probe_invariance.png",
    "03_k_dof_alpha_sweep_and_rollout.png",
    "04_loso_hygiene_and_gates.png",
)

EXPECTED_VIZ_EXPORTS = (
    "plot_exp17e_base_vs_instruct_readout_and_controls",
    "plot_exp17e_double_dissociation_and_probe_invariance",
    "plot_exp17e_k_dof_alpha_sweep_and_rollout",
    "plot_exp17e_loso_hygiene_and_gates",
    "render_all_exp17e_confirmatory_artifacts",
    "render_exp17e_confirmatory_html_report",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_imports(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _metric_row(
    tp: float,
    mf: float | None = None,
    *,
    ent_shift: float = 0.12,
    flip_acc: float = 0.65,
    n_edges: int = 1024,
    n_flip: int = 800,
) -> dict[str, float]:
    mf_val = tp * 1.15 if mf is None else mf
    return {
        "true_push": float(tp),
        "true_push_all": float(tp * 0.92),
        "margin_flip": float(mf_val),
        "margin_flip_all": float(mf_val * 0.92),
        "softmax_spillover": 0.05,
        "softmax_spillover_all": 0.04,
        "target_logprob_gain": float(tp + 0.05),
        "target_logprob_mean": -0.80,
        "flip_target_cand_acc": float(flip_acc),
        "target_cand_acc": float(flip_acc),
        "flip_base_cand_acc": 0.30,
        "base_cand_acc": 0.30,
        "mean_entropy": 0.95,
        "entropy_shift_abs": float(ent_shift),
        "mean_cand_kl_vs_base": 0.08,
        "n_edges": float(n_edges),
        "n_flip_edges": float(n_flip),
    }


_SCENARIOS_CACHE: tuple[Any, ...] | None = None


def _get_scenarios() -> tuple[Any, ...]:
    global _SCENARIOS_CACHE
    if _SCENARIOS_CACHE is None:
        _SCENARIOS_CACHE = build_exp17e_scenarios()
    return _SCENARIOS_CACHE


def _build_synthetic_stage_evals(
    *,
    regime: str = "A",
) -> dict[str, Any]:
    """Construct synthetic Stage 1A/1B eval payloads with custom non-production body IDs."""
    scenarios = _get_scenarios()
    roles_info = analyze_mod.resolve_model_roles_from_manifest(
        [
            {
                "body_id": "alpha_ssm",
                "hf_model_id": "org/alpha-ssm",
                "family": "ssm",
                "role": "donor_ssm_base",
                "pair_group": None,
            },
            {
                "body_id": "beta_tf_base",
                "hf_model_id": "org/beta-base",
                "family": "transformer",
                "role": "target_tf_base",
                "pair_group": "beta",
            },
            {
                "body_id": "beta_tf_inst",
                "hf_model_id": "org/beta-inst",
                "family": "transformer",
                "role": "target_tf_instruct",
                "pair_group": "beta",
            },
            {
                "body_id": "gamma_tf_base",
                "hf_model_id": "org/gamma-base",
                "family": "transformer",
                "role": "target_tf_base",
                "pair_group": "gamma",
            },
            {
                "body_id": "gamma_tf_inst",
                "hf_model_id": "org/gamma-inst",
                "family": "transformer",
                "role": "target_tf_instruct",
                "pair_group": "gamma",
            },
        ]
    )

    donors_by_target: dict[str, list[str]] = {
        "beta_tf_base": ["alpha_ssm", "gamma_tf_base"],
        "beta_tf_inst": ["alpha_ssm", "beta_tf_base"],
        "gamma_tf_base": ["alpha_ssm", "beta_tf_base"],
        "gamma_tf_inst": ["alpha_ssm", "gamma_tf_base"],
    }
    target_bodies = list(donors_by_target.keys())

    per_body_sc_probes: dict[str, dict[str, dict[str, float]]] = {
        bid: {} for bid in roles_info["body_ids"]
    }
    fold_dof_audit_rows: list[dict[str, Any]] = []
    shard_records: list[dict[str, Any]] = []
    per_target_sc_metrics: dict[str, dict[str, Any]] = {tid: {} for tid in target_bodies}

    for s_idx, sc in enumerate(scenarios):
        sid = sc.scenario_id
        arm = str(sc.algebra_class)
        is_nc = arm == "noncommutative"
        jitter = ((s_idx % 5) - 2) * 0.015

        fold_dof_audit_rows.append(
            {
                "scenario_id": sid,
                "arm": arm,
                "min_edges_per_action": 160,
                "o8_support_ratio": 160.0 / 28.0,
                "underdetermined": False,
                "low_support_warning": False,
                "strict_fold_guard_ok": True,
            }
        )

        # Probe accuracies
        for bid in roles_info["body_ids"]:
            is_inst = roles_info["role_by_body"][bid] == "target_tf_instruct"
            if is_nc:
                d75 = 0.72 + jitter
                if is_inst and regime == "D":
                    d75 += 0.18
            else:
                d75 = 0.24 + jitter * 0.5
            per_body_sc_probes[bid][sid] = {
                "d75_ridge_probe_acc": d75,
                "d0_ridge_probe_acc": 0.20,
            }

        for tid in target_bodies:
            is_inst = roles_info["role_by_body"][tid] == "target_tf_instruct"
            d_list = donors_by_target[tid]

            # Default Base & Instruct values per regime
            if regime == "INVALID_LOW_READOUT":
                base_nat = 0.30
            elif regime in ("E", "INDETERMINATE", "A_NO_NATIVE_GAIN"):
                base_nat = 0.52 + jitter
            elif is_nc:
                base_nat = (0.78 if is_inst else 0.42) + jitter
            else:
                base_nat = (0.28 if is_inst else 0.27) + jitter * 0.5

            if is_nc:
                if regime == "E":
                    orc_tp = 0.35 + jitter
                    self_tp = 0.25 + jitter
                    ssm_tp = 0.20 + jitter
                    tf_tp = 0.20 + jitter
                elif regime in ("A", "A_NO_NATIVE_GAIN"):
                    orc_tp = (0.95 if is_inst else 0.35) + jitter
                    self_tp = (0.82 if is_inst else 0.28) + jitter
                    ssm_tp = (0.68 if is_inst else 0.18) + jitter
                    tf_tp = (0.72 if is_inst else 0.20) + jitter
                elif regime == "UNCONFIRMED_G5":
                    # Single scenario dominates LOSO (>= 0.25 share) for Inst-Base SSM gain
                    dom_boost = 9.0 if s_idx == 0 else 0.02
                    orc_tp = (0.95 if is_inst else 0.35) + jitter
                    self_tp = (0.82 if is_inst else 0.28) + jitter
                    ssm_tp = (0.20 + dom_boost if is_inst else 0.18) + jitter
                    tf_tp = (0.72 if is_inst else 0.20) + jitter
                elif regime == "B":
                    orc_tp = (0.90 if is_inst else 0.35) + jitter
                    self_tp = (0.80 if is_inst else 0.25) + jitter
                    ssm_tp = (0.04 if is_inst else 0.15) + jitter
                    tf_tp = (0.05 if is_inst else 0.15) + jitter
                elif regime == "C":
                    orc_tp = (0.90 if is_inst else 0.35) + jitter
                    self_tp = (0.80 if is_inst else 0.25) + jitter
                    ssm_tp = (0.04 if is_inst else 0.15) + jitter
                    tf_tp = (0.72 if is_inst else 0.18) + jitter
                elif regime == "D":
                    orc_tp = (0.95 if is_inst else 0.35) + jitter
                    self_tp = (0.82 if is_inst else 0.25) + jitter
                    ssm_tp = (0.64 if is_inst else 0.18) + jitter
                    tf_tp = (0.68 if is_inst else 0.18) + jitter
                elif regime == "INDETERMINATE":
                    orc_tp = 0.30 + jitter
                    self_tp = 0.22 + jitter
                    ssm_tp = 0.10 + jitter
                    tf_tp = 0.10 + jitter
                elif regime == "INVERTED_AUROC":
                    # Non-comm strictly LOWER than Comm -> tests no max(AUC, 1-AUC)
                    orc_tp = (0.30 if is_inst else 0.20) + jitter
                    self_tp = (0.10 if is_inst else 0.08) + jitter
                    ssm_tp = (0.05 if is_inst else 0.04) + jitter
                    tf_tp = (0.05 if is_inst else 0.04) + jitter
                else:
                    orc_tp = (0.85 if is_inst else 0.35) + jitter
                    self_tp = (0.75 if is_inst else 0.25) + jitter
                    ssm_tp = (0.60 if is_inst else 0.18) + jitter
                    tf_tp = (0.62 if is_inst else 0.18) + jitter
            else:
                if regime == "INVERTED_AUROC":
                    orc_tp, self_tp, ssm_tp, tf_tp = 0.80, 0.70, 0.65, 0.65
                else:
                    orc_tp = 0.12 + jitter * 0.3
                    self_tp = 0.08 + jitter * 0.3
                    ssm_tp = 0.04 + jitter * 0.3
                    tf_tp = 0.04 + jitter * 0.3

            ent_s = 2.10 if regime == "UNCONFIRMED_G5_ENT" else 0.12
            mode_a_map: dict[tuple[str, str], dict[str, Any]] = {
                ("no_intervention", "0p0"): _metric_row(0.0, 0.0, ent_shift=0.0, flip_acc=0.30),
                ("oracle_full", "1p0"): _metric_row(orc_tp * 1.15, ent_shift=ent_s),
                ("oracle_subspace_k8", "1p0"): _metric_row(orc_tp, ent_shift=ent_s),
                ("oracle_subspace_k4", "1p0"): _metric_row(orc_tp * 0.7, ent_shift=ent_s),
                ("oracle_subspace_k16", "1p0"): _metric_row(orc_tp * 1.05, ent_shift=ent_s),
                ("self_sheaf", "1p0"): _metric_row(self_tp, ent_shift=ent_s),
                ("self_sheaf_k4", "1p0"): _metric_row(self_tp * 0.7, ent_shift=ent_s),
                ("self_sheaf_k16", "1p0"): _metric_row(self_tp * 1.04, ent_shift=ent_s),
                ("pure_zero_out", "1p0"): _metric_row(0.02),
                ("rewired_action_null", "1p0"): _metric_row(-0.12),
                ("norm_matched_random", "1p0"): _metric_row(0.01),
            }
            for a_tag, mult in (("0p5", 0.5), ("1p5", 1.25), ("2p0", 1.35)):
                mode_a_map[("self_sheaf", a_tag)] = _metric_row(self_tp * mult)
                mode_a_map[("pure_zero_out", a_tag)] = _metric_row(0.02)
                mode_a_map[("rewired_action_null", a_tag)] = _metric_row(-0.12 * mult)

            donor_roles: dict[str, str] = {}
            donor_dirs: dict[str, dict[str, Any]] = {}
            for d_id in d_list:
                d_role = roles_info["role_by_body"][d_id]
                donor_roles[d_id] = d_role
                is_ssm = d_role == "donor_ssm_base"
                xp = ssm_tp if is_ssm else tf_tp
                donor_dirs[d_id] = {
                    "pairing_kind": "ssm_to_tf"
                    if is_ssm
                    else ("tf_base_to_tf_instruct" if is_inst else "tf_base_to_tf_base"),
                    "direction": "ssm_to_transformer" if is_ssm else "transformer_to_transformer",
                    "donor_role": d_role,
                    "target_role": roles_info["role_by_body"][tid],
                }
                mode_a_map[(f"cross_arch_transfer__{d_id}", "1p0")] = _metric_row(xp, ent_shift=ent_s)
                mode_a_map[(f"cross_arch_transfer_k4__{d_id}", "1p0")] = _metric_row(xp * 0.7)
                mode_a_map[(f"cross_arch_transfer_k16__{d_id}", "1p0")] = _metric_row(xp * 1.04)
                mode_a_map[(f"haar_random_gauge_null__{d_id}", "1p0")] = _metric_row(0.03)
                mode_a_map[(f"shuffled_gauge_null__{d_id}", "1p0")] = _metric_row(0.04)
                mode_a_map[(f"unaligned_donor__{d_id}", "1p0")] = _metric_row(0.06)
                mode_a_map[(f"layer0_donor_transfer__{d_id}", "1p0")] = _metric_row(0.05)
                for a_tag, mult in (("0p5", 0.5), ("1p5", 1.25), ("2p0", 1.35)):
                    mode_a_map[(f"cross_arch_transfer__{d_id}", a_tag)] = _metric_row(xp * mult)
                    mode_a_map[(f"haar_random_gauge_null__{d_id}", a_tag)] = _metric_row(0.03)

            rec = {
                "target_body_id": tid,
                "target_role": roles_info["role_by_body"][tid],
                "target_pair_group": roles_info["pair_group_by_body"][tid],
                "scenario_id": sid,
                "arm": arm,
                "base_native_acc": float(base_nat),
                "donor_roles": donor_roles,
                "donor_pair_directions": donor_dirs,
                "hygiene": {
                    "max_group_overlap_ratio": 0.0,
                    "min_train_edge_coverage_s2s": 1.0,
                },
                "hook_diff": 0.0,
                "hook_tol": 1e-4,
                "shard_cos": 1.0,
                "mode_a": mode_a_map,
                "mode_a2s": {},
            }
            shard_records.append(rec)
            per_target_sc_metrics[tid][sid] = rec

    n_rc = sum(1 for r in shard_records if r["base_native_acc"] >= 0.50)
    stage1a_eval = {
        "per_body_scenario_probes": per_body_sc_probes,
        "probe_summary_by_arm_and_body": {},
        "per_scenario_rollout": {},
        "rollout_summary_by_arm_and_body": {},
        "rollout_summary_by_arm_and_role": {},
        "static_gauge_alignment_cosine": {},
        "fold_dof_audit_rows": fold_dof_audit_rows,
        "min_fold_edges_per_action": 160,
        "min_o8_support_ratio": 160.0 / 28.0,
        "all_folds_strict_guard_ok": True,
    }
    stage1b_eval = {
        "shard_records": shard_records,
        "per_target_sc_metrics": per_target_sc_metrics,
        "primary_alpha_tag": "1p0",
        "zero_alpha_tag": "0p0",
        "max_hook_logit_abs_diff": 0.0,
        "min_shard_cosine": 1.0,
        "all_hook_parity_ok": True,
        "max_entropy_shift_abs": 2.10 if regime == "UNCONFIRMED_G5_ENT" else 0.12,
        "n_readout_capable": n_rc,
        "n_shards": len(shard_records),
    }
    if regime == "E":
        chat_ctrl: dict[str, Any] = {
            "available": True,
            "positive_instruct_gain": True,
            "raw_base_native_acc": {"mean": 0.52},
            "chat_instruct_native_acc": {"mean": 0.88},
            "raw_base_oracle_k8_tp": {"mean": 0.35},
            "chat_instruct_oracle_k8_tp": {"mean": 0.92},
            "chat_instruct_ssm_xarch_tp": {"mean": 0.65},
        }
    else:
        chat_ctrl = {"available": False, "positive_instruct_gain": False}

    steered_metrics = analyze_mod._build_steered_metrics_summary(stage1b_eval, roles_info)
    stats_audit = analyze_mod._build_stats_audit(
        scenarios,
        stage1a_eval,
        stage1b_eval,
        roles_info,
        n_boot=400,
        n_permutations=2000,
        dominance_threshold=0.25,
        seed=18100,
    )
    gates_root, branch_cls, verdict = analyze_mod._evaluate_gates_and_branch(
        scenarios=scenarios,
        stage1a_manifest={"seed": 18100},
        stage1b_manifest={"seed": 18100},
        stage1a_eval=stage1a_eval,
        stage1b_eval=stage1b_eval,
        steered_metrics=steered_metrics,
        stats_audit=stats_audit,
        chat_control=chat_ctrl,
        roles_info=roles_info,
    )
    return {
        "roles_info": roles_info,
        "steered_metrics": steered_metrics,
        "stats_audit": stats_audit,
        "chat_control": chat_ctrl,
        "gates_root": gates_root,
        "branch_cls": branch_cls,
        "verdict": verdict,
        "stage1a_eval": stage1a_eval,
        "stage1b_eval": stage1b_eval,
    }


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene (INV-1), No Hardcodes, & ghost.viz Exports
# ---------------------------------------------------------------------------


def test_analyzer_and_viewer_inv1_hygiene_and_no_hardcodes() -> None:
    for path, forbidden in (
        (ANALYZER_PATH, ANALYZER_FORBIDDEN_IMPORTS),
        (VIEWER_PATH, VIEWER_FORBIDDEN_IMPORTS),
    ):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))

        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Bare assert(s) found in {path}: {bare_asserts}"

        imports = _collect_imports(tree)
        for mod in imports:
            for bad in forbidden:
                assert mod != bad and not mod.startswith(f"{bad}."), (
                    f"Forbidden import {mod!r} in {path}"
                )
        if path == VIEWER_PATH:
            assert "ghost.viz._common" in imports, "Viewer must reuse ghost.viz._common"

        low = src.lower()
        for tok in FORBIDDEN_HARDCODE_TOKENS:
            assert tok not in low, f"Hardcoded token {tok!r} leaked in {path}"


def test_ghost_viz_exports_alphabetical_and_validate_output_dir() -> None:
    for sym in EXPECTED_VIZ_EXPORTS:
        assert hasattr(ghost_viz, sym), f"Missing export ghost.viz.{sym}"
        assert sym in ghost_viz.__all__, f"{sym} missing from ghost.viz.__all__"
    assert list(ghost_viz.__all__) == sorted(ghost_viz.__all__)

    with pytest.raises(ValueError, match="artifacts"):
        analyze_mod.validate_output_dir(Path("artifacts") / "exp17e_test")
    allowed = analyze_mod.validate_output_dir(
        Path("artifacts") / "exp17e_test", allow_artifacts_output=True
    )
    assert allowed == Path("artifacts") / "exp17e_test"


# ---------------------------------------------------------------------------
# 2. Pure-NumPy stats_audit, Gates E17E-G1..G5, & Double Dissociation A..E
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("regime", "expected_branch", "expected_verdict"),
    [
        ("A", "A", "CONFIRMED_BRANCH_A"),
        ("B", "B", "CONFIRMED_BRANCH_B"),
        ("C", "C", "CONFIRMED_BRANCH_C"),
        ("D", "D", "CONFIRMED_BRANCH_D"),
        ("E", "E", "CONFIRMED_BRANCH_E"),
        ("INDETERMINATE", "INDETERMINATE", "INDETERMINATE"),
        ("INVALID_LOW_READOUT", "INDETERMINATE", "INVALID"),
        ("UNCONFIRMED_G5", "A", "UNCONFIRMED_G5_BRANCH_A"),
    ],
)
def test_double_dissociation_branches_and_gate_verdicts(
    regime: str,
    expected_branch: str,
    expected_verdict: str,
) -> None:
    res = _build_synthetic_stage_evals(regime=regime)
    assert res["branch_cls"]["branch"] == expected_branch
    assert res["verdict"] == expected_verdict

    gates = res["gates_root"]["gates"]
    if regime == "INVALID_LOW_READOUT":
        assert gates["E17E-G1"]["passed"] is False
        assert gates["E17E-G1"]["checks"]["readout_capable_ge_1_and_oracle_tp_gt_0"] is False
    elif regime == "UNCONFIRMED_G5":
        assert gates["E17E-G1"]["passed"] is True
        assert gates["E17E-G5"]["passed"] is False
        assert gates["E17E-G5"]["checks"]["loso_non_dominant_and_no_sign_flip"] is False
    elif regime in ("A", "B", "C", "D", "E"):
        assert gates["E17E-G1"]["passed"] is True
        assert gates["E17E-G4"]["passed"] is True
        assert gates["E17E-G5"]["passed"] is True


def test_stats_audit_rigor_one_dir_auroc_ddof1_pair_vs_shard_and_perm_floor() -> None:
    res_a = _build_synthetic_stage_evals(regime="A")
    sa = res_a["stats_audit"]
    sm = res_a["steered_metrics"]

    # 1. Strictly one-directional AUROC (Non-Comm > Comm) + 95% CI
    xa_auc = sa["noncomm_vs_comm_auroc"]["xarch_true_push"]
    assert xa_auc["available"] is True
    assert xa_auc["mann_whitney"]["alternative"] == "greater"
    assert xa_auc["mann_whitney"]["direction_label"] == "noncomm_higher"
    assert xa_auc["mann_whitney"]["auroc"] > 0.9
    assert xa_auc["bootstrap_ci"]["ci_low"] <= xa_auc["mann_whitney"]["auroc"] <= xa_auc["bootstrap_ci"]["ci_high"]

    # Verify AUROC is NEVER flipped via max(AUC, 1 - AUC) when Non-Comm < Comm!
    res_inv = _build_synthetic_stage_evals(regime="INVERTED_AUROC")
    inv_auc = res_inv["stats_audit"]["noncomm_vs_comm_auroc"]["xarch_true_push"]
    assert inv_auc["mann_whitney"]["auroc"] < 0.1

    # 2. ddof=1 alongside ddof=0 & both pair_weighted / target_shard aggregations
    nc_inst_ssm = sm["mode_a"]["noncommutative"]["tf_instruct"]["ssm_base"]
    for agg_k in ("pair_weighted", "target_shard"):
        xa_blk = nc_inst_ssm[agg_k]["cross_arch_transfer"]
        assert "true_push" in xa_blk["std_ddof0"]
        assert "true_push" in xa_blk["sample_std_unbiased"]
        assert xa_blk["sample_std_unbiased"]["true_push"] >= xa_blk["std_ddof0"]["true_push"]

    # 3. Orthogonal O(8) DOF support & LOSO threshold == 0.25
    assert sa["orthogonal_dof_support"]["support_ratio"] >= 5.0
    assert sa["orthogonal_dof_support"]["underdetermined"] is False
    assert sa["dominance_threshold"] == pytest.approx(0.25)
    assert sa["loso_sensitivity_noncomm"]["inst_minus_base_ssm_xarch_true_push"]["dominance_warning"] is False

    # 4. Permutation floor p > 0, Holm-Bonferroni & BH-FDR
    pf = sa["permutation_floor_multiplicity"]
    assert pf["n_permutations"] == 2000
    assert all(p > 0.0 for p in pf["raw_p_values"].values())
    assert set(pf["p_holm"].keys()) == set(pf["raw_p_values"].keys())
    assert set(pf["p_bh_fdr"].keys()) == set(pf["raw_p_values"].keys())


def test_native_gain_false_blocks_branch_a_and_fails_g2() -> None:
    res = _build_synthetic_stage_evals(regime="A_NO_NATIVE_GAIN")
    gates = res["gates_root"]["gates"]
    assert gates["E17E-G1"]["passed"] is True
    assert gates["E17E-G3"]["passed"] is True
    assert gates["E17E-G2"]["checks"]["noncomm_inst_gt_base_native_acc_ci"] is False
    assert gates["E17E-G2"]["passed"] is False
    assert res["branch_cls"]["branch"] != "A"
    assert res["verdict"] != "CONFIRMED_BRANCH_A"


@pytest.mark.parametrize(
    ("hook_fidelity_meta", "expected_parity_ok", "expected_verdict"),
    [
        (
            {"dtype_used": "float32", "max_hook_logit_abs_diff": 0.005, "min_shard_cosine": 0.9999},
            False,
            "INVALID",
        ),
        (
            {"dtype_used": "bfloat16", "max_hook_logit_abs_diff": 0.005, "min_shard_cosine": 0.95},
            False,
            "INVALID",
        ),
        (
            {"dtype_used": "bfloat16", "max_hook_logit_abs_diff": 0.005, "min_shard_cosine": 0.9999},
            True,
            "CONFIRMED_BRANCH_A",
        ),
    ],
)
def test_evaluate_stage1b_shards_nested_hook_fidelity_and_g1_verdict(
    hook_fidelity_meta: dict[str, Any],
    expected_parity_ok: bool,
    expected_verdict: str,
) -> None:
    res_base = _build_synthetic_stage_evals(regime="A")
    scenarios = _get_scenarios()
    sc0 = scenarios[0]
    roles_info = res_base["roles_info"]

    # Build a synthetic Stage 1B shard payload whose top-level metadata omits dtype_used /
    # max_hook_logit_abs_diff / min_shard_cosine and places them strictly inside hook_fidelity.
    rec0 = res_base["stage1b_eval"]["shard_records"][0]
    tid0 = rec0["target_body_id"]
    sid0 = sc0.scenario_id

    base_lp = np.array([[-0.5, -2.0, -2.0, -2.0], [-2.0, -0.5, -2.0, -2.0]], dtype=np.float32)
    steer_lp = np.array([[-2.0, -0.5, -2.0, -2.0], [-0.5, -2.0, -2.0, -2.0]], dtype=np.float32)
    ent = np.array([0.8, 0.8], dtype=np.float32)
    tensors = {
        "mode_a_src_cand_idx": np.array([0, 1], dtype=np.int64),
        "mode_a_dst_cand_idx": np.array([1, 0], dtype=np.int64),
        "mode_a_flip_mask": np.array([1, 1], dtype=np.int8),
        "base_native_correct": np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32),
        "mode_a__no_intervention__a0p0__cand_lp": base_lp,
        "mode_a__no_intervention__a0p0__ent": ent,
        "mode_a__oracle_subspace_k8__a1p0__cand_lp": steer_lp,
        "mode_a__oracle_subspace_k8__a1p0__ent": ent,
    }
    shards_by_target_sc = {
        tid0: {
            sid0: {
                "tensors": tensors,
                "metadata": {
                    "donor_body_ids": list(rec0["donor_roles"].keys()),
                    "donor_pair_directions": rec0["donor_pair_directions"],
                    "hygiene": rec0["hygiene"],
                    "hook_fidelity": dict(hook_fidelity_meta),
                },
                "manifest_entry": {},
            }
        }
    }
    s1b_eval = analyze_mod._evaluate_stage1b_shards(
        [sc0], shards_by_target_sc, roles_info, primary_alpha=1.0
    )
    assert s1b_eval["all_hook_parity_ok"] is expected_parity_ok
    assert s1b_eval["max_hook_logit_abs_diff"] == pytest.approx(
        float(hook_fidelity_meta["max_hook_logit_abs_diff"])
    )
    assert s1b_eval["min_shard_cosine"] == pytest.approx(
        float(hook_fidelity_meta["min_shard_cosine"])
    )

    # Also verify E17E-G1 & verdict when this Stage 1B parity result feeds into _evaluate_gates_and_branch.
    s1b_patched = dict(res_base["stage1b_eval"])
    s1b_patched["all_hook_parity_ok"] = s1b_eval["all_hook_parity_ok"]
    s1b_patched["max_hook_logit_abs_diff"] = s1b_eval["max_hook_logit_abs_diff"]
    s1b_patched["min_shard_cosine"] = s1b_eval["min_shard_cosine"]
    gates_root, _branch_cls, verdict = analyze_mod._evaluate_gates_and_branch(
        scenarios=scenarios,
        stage1a_manifest={"seed": 18100},
        stage1b_manifest={"seed": 18100},
        stage1a_eval=res_base["stage1a_eval"],
        stage1b_eval=s1b_patched,
        steered_metrics=res_base["steered_metrics"],
        stats_audit=res_base["stats_audit"],
        chat_control=res_base["chat_control"],
        roles_info=roles_info,
    )
    assert gates_root["gates"]["E17E-G1"]["checks"]["hook_parity_and_cosine_ge_0p999"] is expected_parity_ok
    assert gates_root["gates"]["E17E-G1"]["passed"] is expected_parity_ok
    assert verdict == expected_verdict


# ---------------------------------------------------------------------------
# 3. Anti-Hardcode Viewer Rendering, Fallbacks, Signed-Zero & --render-only
# ---------------------------------------------------------------------------


def _make_synthetic_summary_for_viewer(res: dict[str, Any], *, neg_zero: bool = False) -> dict[str, Any]:
    nz = -1e-9 if neg_zero else 0.0
    neg_z = -0.0 if neg_zero else 0.0
    summary: dict[str, Any] = {
        "schema_version": analyze_mod.EXP17E_SUMMARY_SCHEMA_VERSION,
        "analysis_version": analyze_mod.EXP17E_ANALYSIS_VERSION,
        "mode": "synthetic_contract",
        "mock_models": True,
        "runtime_sec": 0.42,
        "config": {
            "primary_stalk_dim": 8,
            "stalk_dims": [4, 8, 16],
            "n_cv_folds": 5,
            "n_boot": 400,
            "n_permutations": 2000,
            "dominance_threshold": 0.25,
        },
        "models": res["roles_info"],
        "hygiene": {
            "n_scenarios": 48,
            "n_noncommutative": 24,
            "n_commutative": 24,
            "n_shards": 192,
            "n_readout_capable": 96,
            "min_base_states": 256,
            "min_fold_edges_per_action": 160,
            "min_o8_support_ratio": 160.0 / 28.0,
            "all_folds_strict_guard_ok": True,
            "max_hook_logit_abs_diff": nz,
            "min_shard_cosine": 1.0,
            "all_hook_parity_ok": True,
            "max_entropy_shift_abs": neg_z if neg_zero else 0.12,
        },
        "gates": res["gates_root"],
        "branch_classification": res["branch_cls"],
        "verdict": res["verdict"],
        "steered_metrics": res["steered_metrics"],
        "probe_and_rollout": {
            "probe_summary_by_arm_and_body": {
                "noncommutative": {
                    bid: {
                        "d75_ridge_probe_acc": {"mean": 0.72, "sample_std_unbiased": 0.02},
                        "d0_ridge_probe_acc": {"mean": 0.20, "sample_std_unbiased": 0.01},
                    }
                    for bid in res["roles_info"]["body_ids"]
                }
            },
            "rollout_summary_by_arm_and_role": {
                "noncommutative": {
                    "tf_instruct": {
                        "s2s_1step": {
                            sl: {
                                "self_sheaf__decode_acc": {"mean": 0.75},
                                "cross_arch_transfer__decode_acc": {"mean": 0.68},
                                "rewired_action_null__decode_acc": {"mean": 0.22},
                                "identity__decode_acc": {"mean": 0.25},
                            }
                            for sl in ("all_s2s_edges", "flip_only", "unknown_dst_only", "flip_and_unknown_dst")
                        },
                        "s2s_2step_non_returning": {
                            sl: {
                                "self_sheaf__decode_acc": {"mean": 0.64},
                                "cross_arch_transfer__decode_acc": {"mean": 0.58},
                                "rewired_action_null__decode_acc": {"mean": 0.20},
                                "identity__decode_acc": {"mean": 0.22},
                            }
                            for sl in ("all_s2s_edges", "flip_only", "unknown_dst_only", "flip_and_unknown_dst")
                        },
                    }
                }
            },
            "static_gauge_alignment_cosine": {
                "ssm_base_to_instruct": {"noncommutative": {"test_cos": {"mean": 0.84}}},
                "tf_base_to_tf_instruct": {"noncommutative": {"test_cos": {"mean": 0.91}}},
                "ssm_base_to_base": {"noncommutative": {"test_cos": {"mean": 0.82}}},
            },
        },
        "stats_audit": res["stats_audit"],
        "chat_template_control": res["chat_control"],
        "warnings": [],
    }
    if neg_zero:
        summary["steered_metrics"]["mode_a"]["noncommutative"]["tf_instruct"]["ssm_base"]["target_shard"]["no_intervention"]["true_push"] = nz
        summary["steered_metrics"]["mode_a"]["noncommutative"]["tf_instruct"]["ssm_base"]["target_shard"]["no_intervention"]["margin_flip"] = neg_z
    return summary


def test_viewer_anti_hardcode_signed_zero_and_render_only(tmp_path: Path) -> None:
    res = _build_synthetic_stage_evals(regime="A")
    syn = _make_synthetic_summary_for_viewer(res, neg_zero=True)
    summary_path = tmp_path / "summary.json"
    analyze_mod.save_json_atomic(summary_path, syn)
    before_sha = _sha256(summary_path)

    out_dir = tmp_path / "rendered"
    rc = viewer_main(
        ["--summary-json", str(summary_path), "--output-dir", str(out_dir), "--render-only"]
    )
    assert rc == 0
    assert _sha256(summary_path) == before_sha

    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 10_000, f"PNG {png_name} too small or missing"

    report_path = out_dir / "report.html"
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text
    assert "-0.0%" not in html_text

    html_prose = re.sub(
        r"data:image/png;base64,[A-Za-z0-9+/=]+",
        "data:image/png;base64,<PNG>",
        html_text,
    )
    assert "CONFIRMED_BRANCH_A" in html_prose
    low = html_prose.lower()
    for prod_tok in ("qwen", "mamba", "smollm"):
        assert prod_tok not in low, f"Production token {prod_tok!r} leaked into report.html"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"schema_version": "legacy_v0", "mode": "partial"},
        {"hygiene": {"n_shards": 0}, "gates": {"verdict": "INVALID", "gates": {}}},
    ],
)
def test_viewer_minimal_and_empty_fallbacks(tmp_path: Path, payload: dict[str, Any]) -> None:
    out_dir = tmp_path / "fallback"
    rendered = render_all_exp17e_confirmatory_artifacts(payload, out_dir)
    for png_name in EXPECTED_PNGS:
        p = out_dir / png_name
        assert p.is_file() and p.stat().st_size > 2000
    html_text = rendered["report_html"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4


# ---------------------------------------------------------------------------
# 4. Full End-to-End Stage 1A/1B -> Stage 2 -> 4 PNGs + HTML + --render-only
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_e2e_mock_quick_stage1_to_stage2_and_render_only(tmp_path: Path) -> None:
    run_dir = tmp_path / "e2e_mock_run"
    rc1 = runner_mod.main(
        [
            "--stage",
            "all",
            "--mode",
            "quick",
            "--mock-models",
            "--run-chat-template-control",
            "--output-dir",
            str(run_dir),
        ]
    )
    assert rc1 == 0

    rc2 = analyze_mod.main(
        [
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(run_dir),
            "--n-boot",
            "500",
            "--n-permutations",
            "2000",
        ]
    )
    assert rc2 == 0

    summary_path = run_dir / "summary.json"
    assert summary_path.is_file()
    summary = load_json_strict(summary_path)
    assert summary["schema_version"] == analyze_mod.EXP17E_SUMMARY_SCHEMA_VERSION
    assert summary["mock_models"] is True
    assert summary["hygiene"]["min_fold_edges_per_action"] >= 140
    assert summary["hygiene"]["min_o8_support_ratio"] >= 5.0
    assert summary["hygiene"]["min_shard_cosine"] >= 0.999
    assert summary["gates"]["gates"]["E17E-G1"]["passed"] is True
    assert summary["chat_template_control"]["available"] is True

    for png_name in EXPECTED_PNGS:
        p = run_dir / png_name
        assert p.is_file() and p.stat().st_size > 10_000

    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "-0.000" not in html_text
    assert "-0.00" not in html_text
    assert "-0.0%" not in html_text

    # --render-only must preserve summary.json SHA-256 byte-for-byte
    before_sha = _sha256(summary_path)
    rc_ro = analyze_mod.main(["--render-only", "--output-dir", str(run_dir)])
    assert rc_ro == 0
    assert _sha256(summary_path) == before_sha
