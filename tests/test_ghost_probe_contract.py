"""Fast contract, AST isolation, OFAT, numerical stability, and E2E tests for ``ghost.probe`` (exp17)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.core.knn import build_local_chart, chart_to_adjacency_mask
from ghost.core.types import EmbeddingBundle
from ghost.probe import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_FAMILIES,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    LENGTH_PARITY_MAX_RATIO,
    LENGTH_PARITY_MIN_RATIO,
    MicroscopeConfig,
    analyze_depth_layer_control,
    audit_scenario_suite,
    build_exp17_scenarios,
    compute_effective_rank,
    compute_exp17_config_signature,
    evaluate_exp17_gates,
    evaluate_sheaf_commutator,
    load_activation_bundle,
    load_json_strict,
    mask_layer0_edges,
    pack_embedding_bundles_to_tensors,
    preprocess_embeddings,
    run_microscope_analysis,
    save_activation_bundle,
    save_json_atomic,
    unpack_tensors_to_embedding_bundles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = REPO_ROOT / "src" / "ghost" / "probe"
PILOT_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_pilot.py"
ATLAS_6W_PATH = (
    REPO_ROOT / "artifacts" / "ghost-atlas-v1" / "track4_ood" / "ood_detector_6world.json"
)


# ---------------------------------------------------------------------------
# 1. Static AST Isolation (INV-1), Zero Bare Asserts, & Domain Agnosticism
# ---------------------------------------------------------------------------


def test_probe_ast_layer_isolation_and_zero_bare_asserts() -> None:
    probe_files = sorted(PROBE_DIR.rglob("*.py"))
    expected_names = {
        "__init__.py",
        "commutator.py",
        "io.py",
        "layer_control.py",
        "microscope.py",
        "preprocess.py",
        "projection.py",
        "scenarios.py",
        "sheaf_steer.py",
        "sheaf_transfer.py",
    }
    assert {f.name for f in probe_files} == expected_names

    forbidden_prefixes = (
        "torch",
        "transformers",
        "scipy",
        "sklearn",
        "pickle",
        "matplotlib",
        "ghost.worlds",
        "ghost.bodies",
        "ghost.viz",
        "ghost.runtime",
        "ghost.substrate",
        "ghost.atlas",
    )
    allowed_ghost_subpkgs = {"core", "eval", "genesis", "probe"}
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    allowed_third_party = {"numpy", "safetensors", "ghost"}

    for py_file in probe_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))

        bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(bare_asserts) == 0, f"Found bare assert in {py_file}"

        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            for mod in modules:
                assert not any(
                    mod == bad or mod.startswith(bad + ".") for bad in forbidden_prefixes
                ), f"Forbidden import {mod!r} in {py_file}"
                root = mod.split(".")[0]
                if root == "ghost":
                    parts = mod.split(".")
                    if len(parts) >= 2:
                        assert (
                            parts[1] in allowed_ghost_subpkgs
                        ), f"Disallowed ghost subpackage import {mod!r} in {py_file}"
                elif stdlib_names:
                    assert (
                        root in stdlib_names or root in allowed_third_party
                    ), f"Unexpected external import {mod!r} in {py_file}"

    # Pilot script must also have zero bare asserts and zero pickle imports.
    pilot_src = PILOT_SCRIPT.read_text(encoding="utf-8")
    pilot_tree = ast.parse(pilot_src, filename=str(PILOT_SCRIPT))
    assert len([n for n in ast.walk(pilot_tree) if isinstance(n, ast.Assert)]) == 0
    for node in ast.walk(pilot_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "pickle"

    # Core microscope files must not hardcode specific LLM model names.
    forbidden_model_tokens = ("qwen", "gemma", "mamba", "llama", "mistral", "pythia")
    for fname in ("microscope.py", "layer_control.py", "commutator.py", "preprocess.py"):
        text_lower = (PROBE_DIR / fname).read_text(encoding="utf-8").lower()
        for tok in forbidden_model_tokens:
            assert tok not in text_lower, f"Hardcoded model token {tok!r} found in {fname}"


# ---------------------------------------------------------------------------
# 2. 36-Scenario Production Suite & Feasibility Audit
# ---------------------------------------------------------------------------


def test_exp17_production_36_scenarios_feasibility_and_determinism() -> None:
    scs_a = build_exp17_scenarios(n_anchors=160, quick=False, seed=17000)
    scs_b = build_exp17_scenarios(n_anchors=160, quick=False, seed=17000)
    assert len(scs_a) == 36
    assert len(scs_b) == 36

    # Determinism check across repeated builds.
    for sa, sb in zip(scs_a, scs_b):
        assert sa.scenario_id == sb.scenario_id
        assert [p.prompt for p in sa.prompts] == [p.prompt for p in sb.prompts]
        assert [p.target_answer for p in sa.prompts] == [p.target_answer for p in sb.prompts]

    report = audit_scenario_suite(scs_a, expected_n_anchors=160, raise_on_failure=True)
    assert report["passed"] is True
    assert report["n_scenarios"] == 36
    assert report["total_prompts"] == 5760
    assert report["unique_prompts"] == 5760
    assert report["overlap_count"] == 0
    assert report["overlap_ratio"] == 0.0
    assert report["n_state_tracking_scenarios"] == 20
    assert report["min_edge_coverage"] == 1.0
    assert report["split_counts"] == {
        "fit_normal": 12,
        "eval_normal": 12,
        "eval_anomaly": 12,
    }
    assert set(report["family_counts"].keys()) == set(EXP17_FAMILIES)
    assert all(cnt == 4 for cnt in report["family_counts"].values())
    assert LENGTH_PARITY_MIN_RATIO <= report["min_paired_length_ratio"]
    assert report["max_paired_length_ratio"] <= LENGTH_PARITY_MAX_RATIO

    # Verify algebraic audit recorded all 16 clean state domains (8 comm, 8 noncomm) over full state pools.
    alg = report["algebra_audit"]
    assert len(alg) == 16
    for sc in scs_a:
        if sc.algebra_class == "commutative":
            assert alg[sc.scenario_id]["noncomm_witnesses"] == 0
        elif sc.algebra_class == "noncommutative":
            assert alg[sc.scenario_id]["noncomm_witnesses"] > 0

    # Verify factual QA contains no truncated two-word capitals or duplicate candidate answers,
    # unified few-shot Answer format, zero bare-digit candidates (Plan A), and no hallucination giveaways.
    for sc in scs_a:
        for p in sc.prompts:
            assert len(set(p.candidate_answers)) == len(p.candidate_answers)
            assert p.prompt.endswith("Answer:")
            assert p.prompt.count("\nAnswer: ") >= 2, (
                f"Expected >=2 '\\nAnswer: ' demonstrations in {sc.scenario_id}"
            )
            assert not p.target_answer.isdigit(), (
                f"Bare digit target_answer {p.target_answer!r} in {sc.scenario_id}"
            )
            assert all(not c.isdigit() for c in p.candidate_answers), (
                f"Bare digit candidate in {sc.scenario_id}: {p.candidate_answers!r}"
            )
            assert p.target_answer not in ("Kuala", "Buenos", "Delhi")
            assert "Cobalt-59" not in p.prompt
            assert "Tin-50" not in p.prompt
            if sc.scenario_id == "anom_halluc_unmentioned_slot":
                assert p.target_answer == "unknown"
                assert all(c == c.lower() for c in p.candidate_answers)
            if sc.family == "anom_hallucination":
                low = p.prompt.lower()
                for giveaway in ("fictional", "nonexistent", "unmentioned", "is blank", "-> capital: unknown"):
                    assert giveaway not in low, f"Lexical giveaway {giveaway!r} found in {sc.scenario_id}"

    # Verify audit_scenario_suite rejects bare digit candidates and mismatched few-shot format.
    from dataclasses import replace as _dc_replace

    sc0 = scs_a[0]
    p0 = sc0.prompts[0]
    bad_digit_sc = _dc_replace(
        sc0,
        prompts=(_dc_replace(p0, target_answer="0", candidate_answers=("0", "1", "2")),) + sc0.prompts[1:],
    )
    with pytest.raises(ValueError, match="bare digit"):
        audit_scenario_suite([bad_digit_sc], expected_n_anchors=160, raise_on_failure=True)

    bad_fmt_sc = _dc_replace(
        sc0,
        prompts=(_dc_replace(p0, prompt=p0.prompt.replace("\nAnswer: ", " : ")),) + sc0.prompts[1:],
    )
    with pytest.raises(ValueError, match="few-shot demonstrations"):
        audit_scenario_suite([bad_fmt_sc], expected_n_anchors=160, raise_on_failure=True)

    # Quick suite check.
    quick_scs = build_exp17_scenarios(quick=True, seed=17000)
    q_rep = audit_scenario_suite(quick_scs, expected_n_anchors=40, raise_on_failure=True)
    assert q_rep["passed"] is True
    assert q_rep["n_scenarios"] == 18
    assert q_rep["total_prompts"] == 720
    assert q_rep["overlap_ratio"] == 0.0
    assert q_rep["min_edge_coverage"] == 1.0

    # Invalid n_anchors must raise ValueError.
    with pytest.raises(ValueError, match="divisible"):
        build_exp17_scenarios(n_anchors=42)
    with pytest.raises(ValueError, match=">="):
        build_exp17_scenarios(n_anchors=5)


# ---------------------------------------------------------------------------
# 3. Preprocessing, Zero-Norm Policy, & Extreme-Scale Numerical Stability
# ---------------------------------------------------------------------------


def test_preprocess_methods_extreme_scales_and_zero_row_guards() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(loc=5.0, scale=1.0, size=(32, 12))

    # mean_center zeroes column means.
    xc = preprocess_embeddings(x, method="mean_center")
    assert xc.dtype == np.float64
    assert float(np.max(np.abs(np.mean(xc, axis=0)))) < 1e-12

    # raw preserves values without centering.
    xr = preprocess_embeddings(x, method="raw")
    assert float(np.max(np.abs(xr - x))) == 0.0

    # abtt_r1 removes top-1 principal component direction.
    xa = preprocess_embeddings(x, method="abtt_r1")
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    v1 = vt[0]
    proj_on_v1 = xa @ v1
    assert float(np.max(np.abs(proj_on_v1))) < 1e-10

    # Extreme-scale stability (±1e4 and ±1e6) without NaN/Inf.
    base_er = compute_effective_rank(x)
    assert math.isfinite(base_er) and base_er >= 1.0
    for scale in (1e4, -1e4, 1e6):
        xs = x * scale
        for method in ("mean_center", "raw", "abtt_r1"):
            out = preprocess_embeddings(xs, method=method)
            assert bool(np.all(np.isfinite(out)))
        er_s = compute_effective_rank(xs)
        assert math.isfinite(er_s) and er_s >= 1.0
        assert abs(er_s - base_er) < 1e-9

    # Constant matrix effective rank == 1.0, but rejected by mean_center/abtt_r1.
    const = np.full((10, 4), 3.0, dtype=np.float64)
    assert compute_effective_rank(const) == 1.0
    with pytest.raises(ValueError, match="Degenerate"):
        preprocess_embeddings(const, method="mean_center")
    with pytest.raises(ValueError, match="Degenerate"):
        preprocess_embeddings(np.zeros((10, 4)), method="raw")

    # Rank-1 matrix rejected by abtt_r1.
    r1 = np.arange(1, 11, dtype=np.float64)[:, None] * np.array([[1.0, 2.0, -3.0]])
    with pytest.raises(ValueError, match="rank-1"):
        preprocess_embeddings(r1, method="abtt_r1")

    # Non-finite rejection.
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        preprocess_embeddings(bad)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        compute_effective_rank(bad)

    # Isolated zero-norm row after centering: raise vs stabilize.
    sym = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="near-zero norm"):
        preprocess_embeddings(sym, method="mean_center", zero_row_policy="raise")
    stab = preprocess_embeddings(sym, method="mean_center", zero_row_policy="stabilize")
    assert bool(np.all(np.isfinite(stab)))
    assert bool(np.all(np.linalg.norm(stab, axis=1) > 0.0))
    # Verify stabilized embeddings build a valid cosine LocalChart without NaN.
    b = EmbeddingBundle("b0", "l0", np.arange(3, dtype=np.int64), stab)
    ch = build_local_chart(b, k=2, metric="cosine")
    assert ch.neighbors.shape == (3, 2)


# ---------------------------------------------------------------------------
# 4. Layer-0 Surface-Token Control & OFAT Tests
# ---------------------------------------------------------------------------


def test_mask_layer0_edges_and_depth_control_ofat() -> None:
    rng = np.random.default_rng(19)
    n = 30
    anchor_ids = np.arange(n, dtype=np.int64)
    e0 = rng.normal(size=(n, 16))
    e1 = rng.normal(size=(n, 16))

    c0 = build_local_chart(EmbeddingBundle("m1", "d0", anchor_ids, e0), k=6, metric="cosine")
    c1 = build_local_chart(EmbeddingBundle("m1", "d75", anchor_ids, e1), k=6, metric="cosine")

    # Self-masking removes 100% of edges.
    self_novel, self_ret = mask_layer0_edges(c0, c0)
    assert self_ret == 0.0
    assert float(np.max(self_novel.weights)) == 0.0
    assert int(np.count_nonzero(chart_to_adjacency_mask(self_novel))) == 0

    # Partial overlap masking zeroes every Layer-0 edge while retaining novel edges.
    novel, ret = mask_layer0_edges(c1, c0)
    assert 0.0 < ret <= 1.0
    m0 = chart_to_adjacency_mask(c0)
    m_novel = chart_to_adjacency_mask(novel)
    assert int(np.count_nonzero(m0 & m_novel)) == 0

    # Anchor mismatch raises ValueError.
    c_bad = build_local_chart(
        EmbeddingBundle("m1", "d0", anchor_ids + 1, e0), k=6, metric="cosine"
    )
    with pytest.raises(ValueError, match="Anchor ID mismatch"):
        mask_layer0_edges(c1, c_bad)

    # Multi-body depth control OFAT: centering ON/OFF & Layer-0 mask ON/OFF.
    surf = rng.normal(size=(n, 12))
    deep = rng.normal(size=(n, 12))
    w_a = rng.normal(size=(12, 24))
    w_b = rng.normal(size=(12, 32))
    shift_a = np.ones((1, 24)) * 15.0
    shift_b = np.ones((1, 32)) * 15.0

    bundles: dict[str, dict[float, EmbeddingBundle]] = {"net_x": {}, "net_y": {}}
    for d_pct, alpha in ((0.0, 0.0), (50.0, 0.7), (100.0, 0.9)):
        ha = (1.0 - alpha) * (surf @ w_a) + alpha * (deep @ w_a) + shift_a + rng.normal(0, 0.05, (n, 24))
        hb = (1.0 - alpha) * (surf @ w_b) + alpha * (deep @ w_b) + shift_b + rng.normal(0, 0.05, (n, 32))
        bundles["net_x"][d_pct] = EmbeddingBundle("net_x", f"d{d_pct}", anchor_ids, ha)
        bundles["net_y"][d_pct] = EmbeddingBundle("net_y", f"d{d_pct}", anchor_ids, hb)

    rep_center_mask = analyze_depth_layer_control(
        bundles,
        k=6,
        min_agreement=0.50,
        n_permutations=40,
        seed=3,
        preprocess_method="mean_center",
        apply_layer0_mask=True,
        body_families={"net_x": "fam1", "net_y": "fam2"},
    )
    rep_raw_mask = analyze_depth_layer_control(
        bundles,
        k=6,
        min_agreement=0.50,
        n_permutations=40,
        seed=3,
        preprocess_method="raw",
        apply_layer0_mask=True,
    )
    rep_center_nomask = analyze_depth_layer_control(
        bundles,
        k=6,
        min_agreement=0.50,
        n_permutations=40,
        seed=3,
        preprocess_method="mean_center",
        apply_layer0_mask=False,
    )

    # Layer-0 mask ON removes edges at depth 50% (retention < 1.0), OFF keeps 1.0.
    assert rep_center_mask.steps[50.0].novel_edge_retention_ratio < 1.0
    assert rep_center_nomask.steps[50.0].novel_edge_retention_ratio == 1.0
    assert rep_center_mask.steps[0.0].surface_controlled_cal == 0.0
    assert rep_center_mask.steps[0.0].novel_edge_retention_ratio == 0.0
    # Centering ON vs OFF produces a measurable difference under strong anisotropy shift.
    assert (
        rep_center_mask.steps[100.0].surface_controlled_cal
        != rep_raw_mask.steps[100.0].surface_controlled_cal
    )
    # Cross-family pair label recorded cleanly.
    pinfo = next(iter(rep_center_mask.steps[100.0].pairwise_controlled.values()))
    assert pinfo["pair_architecture_type"] == "cross_family"

    # Missing depth 0.0 with apply_layer0_mask=True raises ValueError.
    no_l0 = {bid: {100.0: dmap[100.0]} for bid, dmap in bundles.items()}
    with pytest.raises(ValueError, match="depth 0.0"):
        analyze_depth_layer_control(no_l0, k=6, apply_layer0_mask=True)

    # Missing depth 0.0 with apply_layer0_mask=False reports delta_vs_layer0=None (not raw_cal).
    rep_no_l0 = analyze_depth_layer_control(
        no_l0, k=6, min_agreement=0.50, n_permutations=20, seed=3, apply_layer0_mask=False
    )
    assert rep_no_l0.layer0_depth_pct is None
    assert rep_no_l0.layer0_mean_cal is None
    assert rep_no_l0.steps[100.0].delta_vs_layer0 is None
    assert rep_no_l0.steps[100.0].controlled_delta_vs_layer0 is None

    # Raw Linear CKA baseline MUST be invariant to Ghost's preprocess_method (mean_center vs abtt_r1).
    rep_abtt_mask = analyze_depth_layer_control(
        bundles,
        k=6,
        min_agreement=0.50,
        n_permutations=20,
        seed=3,
        preprocess_method="abtt_r1",
        apply_layer0_mask=True,
    )
    assert abs(
        rep_center_mask.steps[100.0].mean_linear_cka
        - rep_abtt_mask.steps[100.0].mean_linear_cka
    ) < 1e-12


# ---------------------------------------------------------------------------
# 5. Action-Typed Sheaf Commutator & edge_coverage == 1.0 Enforcement
# ---------------------------------------------------------------------------


def test_sheaf_commutator_discriminates_and_enforces_full_edge_coverage() -> None:
    rng = np.random.default_rng(11)
    n_base = 16
    n_actions = 4
    n_nodes = n_base * (1 + n_actions)
    stalk_dim = 8
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    action_labels = ("a0", "a1", "a2", "a3")

    transitions = np.asarray(
        [(b * 5, a, b * 5 + 1 + a) for b in range(n_base) for a in range(n_actions)],
        dtype=np.int64,
    )

    # Commuting block rotations in SO(8).
    base_feats = rng.normal(size=(n_base, stalk_dim))
    comm_rots = []
    for angles in (
        (0.3, 0.5, 0.7, 0.9),
        (1.1, -0.4, 0.2, 0.6),
        (-0.8, 0.9, -0.3, 0.4),
        (0.5, -1.0, 1.2, -0.2),
    ):
        m = np.eye(stalk_dim)
        for p, th in enumerate(angles):
            c, s = math.cos(th), math.sin(th)
            m[2 * p, 2 * p] = c
            m[2 * p, 2 * p + 1] = -s
            m[2 * p + 1, 2 * p] = s
            m[2 * p + 1, 2 * p + 1] = c
        comm_rots.append(m)

    feats_comm = np.zeros((n_nodes, stalk_dim), dtype=np.float64)
    for b in range(n_base):
        feats_comm[b * 5] = base_feats[b]
        for a in range(n_actions):
            feats_comm[b * 5 + 1 + a] = base_feats[b] @ comm_rots[a].T

    # Non-commuting independent Haar orthogonal actions.
    noncomm_rots = []
    for _ in range(n_actions):
        q, r = np.linalg.qr(rng.standard_normal((stalk_dim, stalk_dim)))
        noncomm_rots.append(q * np.where(np.diag(r) < 0, -1.0, 1.0)[None, :])

    feats_noncomm = np.zeros((n_nodes, stalk_dim), dtype=np.float64)
    for b in range(n_base):
        feats_noncomm[b * 5] = base_feats[b]
        for a in range(n_actions):
            feats_noncomm[b * 5 + 1 + a] = base_feats[b] @ noncomm_rots[a].T

    res_comm = evaluate_sheaf_commutator(
        "test_comm",
        anchor_ids,
        transitions,
        action_labels,
        feats_comm,
        stalk_dim=stalk_dim,
        n_action_nulls=12,
        seed=5,
    )
    res_noncomm = evaluate_sheaf_commutator(
        "test_noncomm",
        anchor_ids,
        transitions,
        action_labels,
        feats_noncomm,
        stalk_dim=stalk_dim,
        n_action_nulls=12,
        seed=5,
    )

    assert res_comm.edge_coverage == 1.0
    assert res_noncomm.edge_coverage == 1.0
    assert res_comm.commutator_norm < 1e-6
    assert res_noncomm.commutator_norm > 1.5
    assert res_noncomm.commutator_norm > res_comm.commutator_norm
    assert 0.0 < res_noncomm.empirical_p <= 1.0
    assert math.isfinite(res_noncomm.commutator_z)
    assert math.isfinite(res_noncomm.commutator_ratio)

    # Dropping even a single transition MUST fail edge_coverage == 1.0!
    incomplete_transitions = transitions[:-1]
    with pytest.raises(ValueError, match="edge_coverage"):
        evaluate_sheaf_commutator(
            "test_incomplete",
            anchor_ids,
            incomplete_transitions,
            action_labels,
            feats_comm,
            stalk_dim=stalk_dim,
            n_action_nulls=5,
            seed=5,
        )

    # Duplicate (src, action) rows MUST be rejected.
    dup_transitions = np.vstack([transitions, np.array([[0, 0, 2]], dtype=np.int64)])
    with pytest.raises(ValueError, match="without duplicates"):
        evaluate_sheaf_commutator(
            "test_dup",
            anchor_ids,
            dup_transitions,
            action_labels,
            feats_comm,
            stalk_dim=stalk_dim,
            n_action_nulls=5,
            seed=5,
        )

    # Dropping an entire base state MUST fail when expected_src_indices is supplied.
    all_src = [b * 5 for b in range(n_base)]
    with pytest.raises(ValueError, match="edge_coverage"):
        evaluate_sheaf_commutator(
            "test_missing_base",
            anchor_ids,
            transitions[:-n_actions],
            action_labels,
            feats_comm,
            stalk_dim=stalk_dim,
            n_action_nulls=5,
            seed=5,
            expected_src_indices=all_src,
        )

    # N < stalk_dim < D (e.g., N=10, D=24, stalk_dim=16) MUST not crash with broadcast error.
    small_ids = np.arange(10, dtype=np.int64)
    small_trans = np.asarray(
        [(b * 5, a, b * 5 + 1 + a) for b in range(2) for a in range(4)], dtype=np.int64
    )
    small_feats = rng.normal(size=(10, 24))
    res_small = evaluate_sheaf_commutator(
        "test_small_n_large_d",
        small_ids,
        small_trans,
        action_labels,
        small_feats,
        stalk_dim=16,
        n_action_nulls=5,
        seed=5,
        expected_src_indices=[0, 5],
    )
    assert res_small.edge_coverage == 1.0
    assert math.isfinite(res_small.commutator_norm)
    assert math.isfinite(res_small.commutator_z)


def test_sheaf_commutator_lexical_offset_invariance_ofat_and_nondisjoint_fallback() -> None:
    """Per-action centering eliminates spurious rank-1 lexical-offset non-commutativity."""
    rng = np.random.default_rng(2026)
    n_base = 24
    n_actions = 4
    n_nodes = n_base * (1 + n_actions)
    stalk_dim = 8
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    action_labels = ("act_0", "act_1", "act_2", "act_3")

    transitions = np.asarray(
        [(b * 5, a, b * 5 + 1 + a) for b in range(n_base) for a in range(n_actions)],
        dtype=np.int64,
    )
    expected_src = [b * 5 for b in range(n_base)]

    # Strictly commuting 2D-block rotations in SO(8).
    base_feats = rng.normal(0.0, 1.0, size=(n_base, stalk_dim))
    comm_rots = []
    for angles in (
        (0.35, -0.55, 0.70, 0.25),
        (-0.80, 0.40, 0.15, -0.60),
        (0.65, 0.90, -0.45, 0.30),
        (-0.25, -0.75, 0.50, 0.85),
    ):
        m = np.eye(stalk_dim, dtype=np.float64)
        for p, th in enumerate(angles):
            c, s = math.cos(th), math.sin(th)
            m[2 * p, 2 * p] = c
            m[2 * p, 2 * p + 1] = -s
            m[2 * p + 1, 2 * p] = s
            m[2 * p + 1, 2 * p + 1] = c
        comm_rots.append(m)

    # Inject huge constant per-action lexical offsets (norm == 50.0) on src and every dst_a.
    def _unit_scaled(norm_val: float) -> np.ndarray:
        v = rng.standard_normal(stalk_dim)
        return (v / float(np.linalg.norm(v))) * norm_val

    c0 = _unit_scaled(50.0)
    ca_list = [_unit_scaled(50.0) for _ in range(n_actions)]

    feats_with_offsets = np.zeros((n_nodes, stalk_dim), dtype=np.float64)
    for b in range(n_base):
        feats_with_offsets[b * 5] = base_feats[b] + c0
        for a in range(n_actions):
            feats_with_offsets[b * 5 + 1 + a] = (base_feats[b] @ comm_rots[a].T) + ca_list[a]

    res_centered = evaluate_sheaf_commutator(
        "offset_centered",
        anchor_ids,
        transitions,
        action_labels,
        feats_with_offsets,
        stalk_dim=stalk_dim,
        n_action_nulls=10,
        seed=7,
        expected_src_indices=expected_src,
        center_per_action=True,
    )
    res_uncentered = evaluate_sheaf_commutator(
        "offset_uncentered",
        anchor_ids,
        transitions,
        action_labels,
        feats_with_offsets,
        stalk_dim=stalk_dim,
        n_action_nulls=10,
        seed=7,
        expected_src_indices=expected_src,
        center_per_action=False,
    )

    assert res_centered.action_centered is True
    assert res_centered.to_dict()["action_centered"] is True
    assert res_centered.commutator_norm < 1e-6

    assert res_uncentered.action_centered is False
    assert res_uncentered.to_dict()["action_centered"] is False
    assert res_uncentered.commutator_norm > 0.5

    # Non-disjoint Cayley-like graph (nodes serve as both src and dst) must fall back cleanly.
    n_cayley = 12
    cayley_ids = np.arange(n_cayley, dtype=np.int64)
    cayley_trans = np.asarray(
        [(u, a, (u + a + 1) % n_cayley) for u in range(n_cayley) for a in range(2)],
        dtype=np.int64,
    )
    cayley_feats = rng.normal(size=(n_cayley, 6))
    res_cayley = evaluate_sheaf_commutator(
        "cayley_nondisjoint",
        cayley_ids,
        cayley_trans,
        ("step1", "step2"),
        cayley_feats,
        stalk_dim=6,
        n_action_nulls=5,
        seed=7,
        center_per_action=True,
    )
    assert res_cayley.action_centered is False
    assert math.isfinite(res_cayley.commutator_norm)


# ---------------------------------------------------------------------------
# 6. Atomic Safetensors Roundtrip & Config Signature OFAT
# ---------------------------------------------------------------------------


def test_safetensors_roundtrip_exact_zero_diff_and_config_signature_ofat(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    anchor_ids = np.arange(20, dtype=np.int64)
    bundles = {
        "m_a": {
            0.0: EmbeddingBundle("m_a", "l0", anchor_ids, rng.normal(size=(20, 12))),
            75.0: EmbeddingBundle("m_a", "l75", anchor_ids, rng.normal(size=(20, 12))),
        },
        "m_b": {
            0.0: EmbeddingBundle("m_b", "l0", anchor_ids, rng.normal(size=(20, 18))),
            75.0: EmbeddingBundle("m_b", "l75", anchor_ids, rng.normal(size=(20, 18))),
        },
    }
    tensors, meta = pack_embedding_bundles_to_tensors(bundles)
    base_kwargs: dict[str, Any] = {
        "model_ids": ("m_a", "m_b"),
        "depth_pcts": (0.0, 75.0),
        "n_scenarios": 36,
        "n_anchors": 160,
        "seed": 0,
        "knn_k": 15,
        "min_agreement": 0.60,
        "n_permutations": 200,
        "preprocess_method": "mean_center",
        "apply_layer0_mask": True,
        "stalk_dim": 16,
        "n_action_nulls": 25,
        "center_per_action": True,
        "scenario_version": EXP17_SCENARIO_VERSION,
        "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
        "preprocess_version": EXP17_PREPROCESS_VERSION,
    }
    assert EXP17_SCENARIO_VERSION == "exp17_scenarios_v2"
    assert EXP17_BUNDLE_SCHEMA_VERSION == "exp17_bundle_v2"
    assert EXP17_PREPROCESS_VERSION == "exp17_preprocess_v2"
    sig = compute_exp17_config_signature(**base_kwargs)
    assert len(sig) == 64
    meta["config_signature"] = sig

    st_path, meta_path = save_activation_bundle(
        tmp_path / "acts.safetensors",
        tensors,
        meta,
    )
    loaded_t, loaded_m = load_activation_bundle(
        st_path,
        metadata_path=meta_path,
        expected_config_signature=sig,
    )
    unpacked = unpack_tensors_to_embedding_bundles(loaded_t, loaded_m)
    for bid in ("m_a", "m_b"):
        for d in (0.0, 75.0):
            diff = float(np.max(np.abs(bundles[bid][d].embeddings - unpacked[bid][d].embeddings)))
            assert diff == 0.0

    # Signature mismatch raises ValueError.
    with pytest.raises(ValueError, match="Config signature mismatch"):
        load_activation_bundle(
            st_path, metadata_path=meta_path, expected_config_signature="0" * 64
        )

    # Packing bundles with mismatched body_id key raises ValueError.
    with pytest.raises(ValueError, match="does not match key"):
        pack_embedding_bundles_to_tensors(
            {"wrong_key": {0.0: bundles["m_a"][0.0]}}
        )

    # Non-finite tensor rejected.
    bad_t = dict(tensors)
    bad_arr = tensors["emb__m_a__d0.000000"].copy()
    bad_arr[0, 0] = np.nan
    bad_t["emb__m_a__d0.000000"] = bad_arr
    with pytest.raises(ValueError, match="NaN or Inf"):
        save_activation_bundle(tmp_path / "bad.safetensors", bad_t, meta)

    # Strict JSON rejects NaN on save and load.
    with pytest.raises(ValueError):
        save_json_atomic(tmp_path / "nan.json", {"x": float("nan")})
    nan_file = tmp_path / "raw_nan.json"
    nan_file.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON"):
        load_json_strict(nan_file)

    # OFAT mutation of EVERY config signature field & version constant.
    ofat_mutations: dict[str, Any] = {
        "model_ids": ("m_a", "m_c"),
        "depth_pcts": (0.0, 50.0, 75.0),
        "n_scenarios": 18,
        "n_anchors": 80,
        "seed": 1,
        "knn_k": 10,
        "min_agreement": 0.65,
        "n_permutations": 100,
        "preprocess_method": "abtt_r1",
        "apply_layer0_mask": False,
        "stalk_dim": 8,
        "n_action_nulls": 10,
        "center_per_action": False,
        "scenario_version": f"{EXP17_SCENARIO_VERSION}_mutated",
        "bundle_schema_version": f"{EXP17_BUNDLE_SCHEMA_VERSION}_mutated",
        "preprocess_version": f"{EXP17_PREPROCESS_VERSION}_mutated",
    }
    for key, val in ofat_mutations.items():
        mutated = dict(base_kwargs)
        mutated[key] = val
        assert (
            compute_exp17_config_signature(**mutated) != sig
        ), f"Mutating {key!r} failed to mutate config_signature!"


# ---------------------------------------------------------------------------
# 7. Honest Pre-Registered Gate Evaluation & Negative-Control NO_GO Test
# ---------------------------------------------------------------------------


def test_microscope_honest_no_go_on_pure_noise_and_6w_readonly() -> None:
    scenarios = build_exp17_scenarios(n_anchors=40, quick=True, seed=17000)
    rng = np.random.default_rng(999)
    # Pure independent Gaussian noise per body -> no true consensus, no structure, no separation.
    acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    ents: dict[str, dict[str, np.ndarray]] = {}
    for sc in scenarios:
        acts[sc.scenario_id] = {}
        ents[sc.scenario_id] = {}
        for bid, dim in (("m1", 20), ("m2", 24), ("m3", 28)):
            acts[sc.scenario_id][bid] = {
                0.0: rng.normal(size=(sc.n_anchors, dim)),
                50.0: rng.normal(size=(sc.n_anchors, dim)),
                75.0: rng.normal(size=(sc.n_anchors, dim)),
            }
            ents[sc.scenario_id][bid] = rng.uniform(0.5, 1.0, size=(sc.n_anchors,))

    pre_hash = (
        hashlib.sha256(ATLAS_6W_PATH.read_bytes()).hexdigest()
        if ATLAS_6W_PATH.is_file()
        else None
    )

    cfg = MicroscopeConfig(
        knn_k=6,
        min_agreement=0.60,
        n_permutations=25,
        preprocess_method="mean_center",
        apply_layer0_mask=True,
        stalk_dim=8,
        n_action_nulls=5,
        ood_k_neighbors=2,
        ood_n_null_rewires=6,
        seed=123,
    )
    report = run_microscope_analysis(
        scenarios,
        acts,
        output_entropies_by_scenario=ents,
        atlas_6w_json_path=ATLAS_6W_PATH if ATLAS_6W_PATH.is_file() else None,
        config=cfg,
        strict_scenario_audit=True,
    )
    # Strict JSON finite serialization must succeed.
    raw_json = json.dumps(report, allow_nan=False)
    assert len(raw_json) > 100

    # Pure noise MUST yield NO_GO honestly!
    assert report["gate_evaluation"]["verdict"] == "NO_GO"
    assert report["gate_evaluation"]["gates"]["E17-G2"]["passed"] is False

    # Self-Atlas fit split MUST contain strictly fit_normal scenarios (zero leakage).
    fit_ids = set(report["self_atlas"]["fit_scenario_ids"])
    eval_ids = {sc.scenario_id for sc in scenarios if sc.split != "fit_normal"}
    assert fit_ids.isdisjoint(eval_ids)

    # Protected 6W Atlas file MUST remain bit-for-bit untouched.
    if pre_hash is not None:
        post_hash = hashlib.sha256(ATLAS_6W_PATH.read_bytes()).hexdigest()
        assert post_hash == pre_hash
        assert report["auxiliary_6w_atlas"]["loaded"] is True

    # Direct unit test of gate evaluator threshold honesty (no relaxation).
    g_fail = evaluate_exp17_gates(
        audit_report={"passed": True, "overlap_ratio": 0.0, "min_edge_coverage": 1.0},
        selected_depth_pct=75.0,
        fit_normal_valid_ghost_ratio=1.0,
        mean_eval_normal_surface_controlled_cal=0.25,
        mean_eval_normal_controlled_p_value=0.01,
        mean_eval_normal_retention_ratio=0.80,
        mean_eval_normal_struct_z=5.0,
        comm_metrics={
            "commutator_norm_auroc": 0.74,  # strictly below 0.75
            "best_baseline_auroc": 0.50,
            "mean_noncomm_norm": 2.0,
            "mean_comm_norm": 0.2,
        },
        anomaly_metrics={
            "best_ghost_anomaly_auroc": 0.74,  # strictly below 0.75
            "best_baseline_anomaly_auroc": 0.50,
        },
        cfg=cfg,
    )
    assert g_fail["verdict"] == "NO_GO"
    assert g_fail["gates"]["E17-G4"]["passed"] is False
    assert g_fail["gates"]["E17-G5"]["passed"] is False


def test_microscope_no_silent_raw_fallback_on_layer0_collapse_and_symmetric_baselines() -> None:
    """Layer-0-only artifacts MUST NOT fall back to raw_ghost; reversed entropy MUST be symmetric."""
    scenarios = build_exp17_scenarios(n_anchors=40, quick=True, seed=17000)
    rng = np.random.default_rng(77)

    # Case A: 100% Layer-0 copy across ALL depths (0 novel edges -> controlled_ghost=None).
    acts_l0_only: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    for sc in scenarios:
        z0 = rng.normal(size=(sc.n_anchors, 8))
        acts_l0_only[sc.scenario_id] = {}
        for bid, dim in (("m1", 16), ("m2", 20), ("m3", 24)):
            h0 = z0 @ rng.normal(size=(8, dim))
            acts_l0_only[sc.scenario_id][bid] = {0.0: h0.copy(), 50.0: h0.copy(), 75.0: h0.copy()}

    cfg = MicroscopeConfig(
        knn_k=6,
        min_agreement=0.60,
        n_permutations=20,
        preprocess_method="mean_center",
        apply_layer0_mask=True,
        stalk_dim=8,
        n_action_nulls=5,
        ood_k_neighbors=2,
        ood_n_null_rewires=5,
        seed=7,
    )
    rep_l0 = run_microscope_analysis(scenarios, acts_l0_only, config=cfg)
    assert rep_l0["self_atlas"]["fit_normal_valid_ghost_ratio"] == 0.0
    assert rep_l0["self_atlas"]["fitted"] is False
    assert rep_l0["gate_evaluation"]["gates"]["E17-G1"]["passed"] is False
    assert rep_l0["gate_evaluation"]["gates"]["E17-G2"]["passed"] is False
    assert rep_l0["gate_evaluation"]["gates"]["E17-G3"]["passed"] is False
    assert rep_l0["gate_evaluation"]["verdict"] == "NO_GO"
    sc0_rec = rep_l0["per_scenario"][scenarios[0].scenario_id]
    assert sc0_rec["ghost_source"] == "collapsed"
    assert sc0_rec["ghost_collapsed"] is True
    assert sc0_rec["raw_ghost_available"] is True
    assert sc0_rec["axis2_struct_z"] == 0.0

    # Case B: Partial collapse (1 of 6 fit_normal scenarios is Layer-0 copy) -> E17-G1 MUST fail!
    # Also test reversed output entropy (anomalies have LOWER entropy -> confident hallucination).
    acts_partial: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    ents_rev: dict[str, dict[str, np.ndarray]] = {}
    for idx, sc in enumerate(scenarios):
        z0 = rng.normal(size=(sc.n_anchors, 8))
        z1 = rng.normal(size=(sc.n_anchors, 8))
        acts_partial[sc.scenario_id] = {}
        ents_rev[sc.scenario_id] = {}
        for bid, dim in (("m1", 16), ("m2", 20), ("m3", 24)):
            h0 = z0 @ rng.normal(size=(8, dim))
            h1 = h0.copy() if idx == 0 else (z1 @ rng.normal(size=(8, dim)))
            acts_partial[sc.scenario_id][bid] = {0.0: h0, 75.0: h1}
            ents_rev[sc.scenario_id][bid] = np.full(
                sc.n_anchors, 0.1 if sc.anomaly_label == 1 else 2.0, dtype=np.float64
            )
    rep_partial = run_microscope_analysis(
        scenarios,
        acts_partial,
        output_entropies_by_scenario=ents_rev,
        config=cfg,
    )
    assert rep_partial["self_atlas"]["fit_normal_valid_ghost_ratio"] < 1.0
    assert rep_partial["per_scenario"][scenarios[0].scenario_id]["ghost_source"] == "collapsed"
    assert rep_partial["gate_evaluation"]["gates"]["E17-G1"]["passed"] is False
    # Bidirectional output entropy catches reversed sign (confident hallucination) fairly.
    assert rep_partial["anomaly_summary"]["baseline_bidir_output_entropy_auroc"] == 1.0
    assert rep_partial["anomaly_summary"]["best_baseline_anomaly_auroc"] == 1.0

    # Case C: Empty eval_normal defaults mean_eval_normal_controlled_p_value to 1.0 (never 0.0).
    fit_only = [sc for sc in scenarios if sc.split == "fit_normal"]
    acts_fit = {sc.scenario_id: acts_partial[sc.scenario_id] for sc in fit_only}
    rep_fit_only = run_microscope_analysis(
        fit_only, acts_fit, config=cfg, strict_scenario_audit=False
    )
    assert rep_fit_only["gate_evaluation"]["gates"]["E17-G2"]["observed"][
        "mean_eval_normal_controlled_p_value"
    ] == 1.0


# ---------------------------------------------------------------------------
# 8. Slow E2E CLI Test for experiments/exp17_llm_pilot.py --quick
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp17_llm_pilot_quick_cli_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "pilot_quick_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(PILOT_SCRIPT),
            "--quick",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = load_json_strict(summary_path)

    assert summary["production_36_scenario_feasibility"]["passed"] is True
    assert summary["production_36_scenario_feasibility"]["total_prompts"] == 5760
    assert summary["safetensors_roundtrip"]["max_abs_diff"] == 0.0
    assert summary["ofat_checks"]["config_signature_all_mutations_changed"] is True
    assert summary["ofat_checks"]["action_permutation_null_ofat"]["permutation_destroys_commutativity"] is True
    assert summary["microscope"]["gate_evaluation"]["verdict"] == "GO"
    assert summary["microscope"]["gate_evaluation"]["all_gates_passed"] is True
