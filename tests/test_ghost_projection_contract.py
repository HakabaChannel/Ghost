"""Fast contract, AST isolation, leakage, adversarial mock, OFAT, stability, and gate tests for ``ghost.probe.projection`` (exp17b)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.probe import (
    PROJECTION_ANALYSIS_VERSION,
    ProjectionConfig,
    ScenarioPrompt,
    ScenarioSpec,
    build_cv_folds,
    build_exp17_scenarios,
    chance_normalized_accuracy,
    classify_scenario_pool,
    decode_harmonic_label_prop,
    evaluate_exp17b_gates,
    evaluate_pillar1_depth_readout,
    evaluate_pillar2_pure_ghost,
    evaluate_pillar3_lomo_projection,
    evaluate_pillar4_sheaf_generalization,
    fit_predict_dual_ridge_cv,
    run_projection_pilot_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTION_PATH = REPO_ROOT / "src" / "ghost" / "probe" / "projection.py"


# ---------------------------------------------------------------------------
# Helpers for synthetic state-tracking & QA scenarios
# ---------------------------------------------------------------------------


def _make_state_scenario(
    *,
    scenario_id: str,
    n_base_states: int = 16,
    n_classes: int = 4,
    anomaly_label: int = 0,
    algebra_class: str = "noncommutative",
    seed: int = 0,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    n_actions = 4
    block = 1 + n_actions
    n_nodes = n_base_states * block
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    cands = tuple(f"cls_{c}" for c in range(n_classes))

    prompts: list[ScenarioPrompt] = []
    transitions: list[tuple[int, int, int]] = []
    for b in range(n_base_states):
        base_cls = b % n_classes
        src_idx = b * block
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_idx,
                prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nBase {b}\nAnswer:",
                target_answer=cands[base_cls],
                candidate_answers=cands,
                base_state_idx=b,
                action_idx=None,
            )
        )
        for a in range(n_actions):
            dst_idx = src_idx + 1 + a
            if anomaly_label == 0:
                dst_cls = (base_cls + a + 1) % n_classes
            else:
                dst_cls = int(rng.integers(0, n_classes))
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_idx,
                    prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nBase {b} act {a}\nAnswer:",
                    target_answer=cands[dst_cls],
                    candidate_answers=cands,
                    base_state_idx=b,
                    action_idx=a,
                )
            )
            transitions.append((src_idx, a, dst_idx))

    return ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_logic_corrupt" if anomaly_label == 1 else "normal_noncomm_state",
        split="eval_anomaly" if anomaly_label == 1 else "fit_normal",
        cluster_label="state_test",
        anomaly_label=anomaly_label,
        is_state_tracking=True,
        algebra_class="corrupted" if anomaly_label == 1 else algebra_class,
        seed=seed,
        anchor_ids=anchor_ids,
        prompts=tuple(prompts),
        action_labels=("act_0", "act_1", "act_2", "act_3"),
        transitions=np.asarray(transitions, dtype=np.int64),
        n_base_states=n_base_states,
        domain_key=f"dom_{scenario_id}",
        metadata={},
    )


def _sample_haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64)


def _make_structured_state_embeddings(
    scenario: ScenarioSpec,
    *,
    body_dims: dict[str, int],
    seed: int = 0,
    corrupt_transitions: bool = False,
    layer0_offset: float = 500.0,
    action_offset_scale: float = 100.0,
    body_noise_scales: dict[str, float] | None = None,
    scale_factor: float = 1.0,
) -> dict[str, dict[float, np.ndarray]]:
    """Build multi-body embeddings with shared latent class + orthogonal action geometry."""
    rng = np.random.default_rng(seed)
    n = len(scenario.prompts)
    latent_dim = 8
    classes = sorted({p.target_answer for p in scenario.prompts})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    # Distinct class prototypes in latent_dim.
    class_centers = rng.normal(0.0, 3.0, size=(n_classes, latent_dim))

    # Orthogonal non-trivial action rotations Q_a != I in R^{latent_dim x latent_dim}.
    q_true = [_sample_haar_orthogonal(rng, latent_dim) for _ in range(4)]

    # Base states inherit class-conditioned latent coords + base variation.
    h_latent = np.zeros((n, latent_dim), dtype=np.float64)
    assert scenario.transitions is not None
    src_nodes = sorted({int(u) for u in scenario.transitions[:, 0].tolist()})
    for u in src_nodes:
        c_u = cls_to_idx[scenario.prompts[u].target_answer]
        h_latent[u] = class_centers[c_u] + rng.normal(0.0, 0.8, size=latent_dim)

    for u, a, v in scenario.transitions.tolist():
        if corrupt_transitions:
            h_latent[v] = rng.normal(0.0, 2.0, size=latent_dim)
        else:
            # Exact orthogonal transport h_v = Q_a h_u (row vector: h_u @ Q_a.T) + class signal.
            c_v = cls_to_idx[scenario.prompts[v].target_answer]
            h_latent[v] = (h_latent[u] @ q_true[a].T) + 0.5 * class_centers[c_v]

    # Orthogonal distractor latent space for Layer-0 surface geometry.
    l0_latent = rng.normal(0.0, 1.0, size=(n, latent_dim))

    out: dict[str, dict[float, np.ndarray]] = {}
    for b_idx, (bid, dim) in enumerate(sorted(body_dims.items())):
        w_d50, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))
        w_d0, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))
        noise_sd = 0.08 if body_noise_scales is None else float(body_noise_scales.get(bid, 0.08))

        # Layer-0: huge constant surface offset + orthogonal distractor + low-SNR jitter.
        emb_d0 = (
            layer0_offset
            + (l0_latent @ w_d0.T) * 0.25
            + rng.normal(0.0, 0.05, size=(n, dim))
        )

        # Depth 50%: shared latent geometry + huge constant action lexical offsets c_a.
        emb_d50 = (h_latent @ w_d50.T) + rng.normal(0.0, noise_sd, size=(n, dim))
        if action_offset_scale > 0.0:
            c_src = rng.standard_normal(dim)
            c_src = (c_src / np.linalg.norm(c_src)) * action_offset_scale
            c_acts = []
            for _ in range(4):
                v_a = rng.standard_normal(dim)
                c_acts.append((v_a / np.linalg.norm(v_a)) * action_offset_scale)
            for idx, p in enumerate(scenario.prompts):
                if p.action_idx is None:
                    emb_d50[idx] += c_src
                else:
                    emb_d50[idx] += c_acts[int(p.action_idx)]

        # Intermediate & final depths for multi-depth Pillar 1 verification.
        emb_d100 = 0.7 * emb_d50 + 0.3 * rng.normal(0.0, 1.0, size=(n, dim))

        out[bid] = {
            0.0: emb_d0 * scale_factor,
            50.0: emb_d50 * scale_factor,
            100.0: emb_d100 * scale_factor,
        }
    return out


# ---------------------------------------------------------------------------
# 1. AST Isolation (INV-1), Zero Bare Asserts, & Zero Hardcoding
# ---------------------------------------------------------------------------


def test_projection_ast_isolation_zero_bare_asserts_and_zero_hardcoding() -> None:
    src = PROJECTION_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PROJECTION_PATH))

    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0, "projection.py must contain zero bare assert statements."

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
    allowed_third_party = {"numpy", "ghost"}

    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        for mod in modules:
            assert not any(
                mod == bad or mod.startswith(bad + ".") for bad in forbidden_prefixes
            ), f"Forbidden import {mod!r} in projection.py"
            root = mod.split(".")[0]
            if root == "ghost":
                parts = mod.split(".")
                if len(parts) >= 2:
                    assert parts[1] in allowed_ghost_subpkgs
            elif stdlib_names:
                assert root in stdlib_names or root in allowed_third_party

    text_lower = src.lower()
    forbidden_tokens = (
        "qwen",
        "mamba",
        "smollm",
        "gemma",
        "llama",
        "mistral",
        "pythia",
        "anom_halluc",
        "fit_qa_factual_world",
    )
    for tok in forbidden_tokens:
        assert tok not in text_lower, f"Hardcoded token {tok!r} found in projection.py"


# ---------------------------------------------------------------------------
# 2. Dynamic Pool Classification on Full 36 Real exp17 Scenarios
# ---------------------------------------------------------------------------


def test_dynamic_pool_classification_on_full_36_exp17_scenarios() -> None:
    scenarios = build_exp17_scenarios(seed=17000, n_anchors=160)
    assert len(scenarios) == 36

    counts: dict[str, int] = {}
    for sc in scenarios:
        info = classify_scenario_pool(sc, min_class_count_threshold=2)
        pool = str(info["pool"])
        counts[pool] = counts.get(pool, 0) + 1
        assert 0.0 < info["majority_acc"] <= 1.0
        assert 0.0 < info["uniform_chance_acc"] <= 1.0

    assert counts == {
        "primary_state_normal": 16,
        "anomaly_state_corrupt": 4,
        "secondary_qa_normal": 7,
        "anomaly_qa_cf": 3,
        "excluded_degenerate": 6,
    }


# ---------------------------------------------------------------------------
# 3. Strict 4-Fold Group CV 0% Overlap & Label Permutation Null
# ---------------------------------------------------------------------------


def test_group_cv_zero_overlap_and_label_permutation_null() -> None:
    sc = _make_state_scenario(scenario_id="grp_cv_check", n_base_states=20, seed=7)
    folds, max_ov = build_cv_folds(sc, n_folds=4, seed=13)
    assert max_ov == 0.0
    assert len(folds) == 4

    seen_groups: list[int] = []
    seen_indices: set[int] = set()
    for tr, te in folds:
        assert len(set(tr.tolist()) & set(te.tolist())) == 0
        tr_g = {sc.prompts[int(i)].base_state_idx for i in tr}
        te_g = {sc.prompts[int(i)].base_state_idx for i in te}
        assert len(tr_g & te_g) == 0
        seen_groups.extend(int(g) for g in te_g if g is not None)
        seen_indices.update(te.tolist())

    assert len(seen_groups) == 20
    assert set(seen_groups) == set(range(20))
    assert seen_indices == set(range(len(sc.prompts)))

    # Signal embeddings achieve high accuracy while permuted labels drop near chance.
    acts = _make_structured_state_embeddings(
        sc, body_dims={"b0": 24, "b1": 28}, seed=19, action_offset_scale=0.0
    )
    pinfo = classify_scenario_pool(sc)
    cfg = ProjectionConfig(knn_k=5, n_label_nulls=8, consensus_n_permutations=10, seed=3)
    p1 = evaluate_pillar1_depth_readout(sc, acts, folds, pinfo, config=cfg)
    assert p1["mean_analysis_depth_ridge_acc"] > 0.75
    assert p1["mean_label_permuted_null_acc"] < pinfo["majority_acc"] + 0.12
    assert p1["mean_analysis_depth_ridge_acc"] - p1["mean_label_permuted_null_acc"] > 0.40


# ---------------------------------------------------------------------------
# 4. Adversarial Mock Tests (Layer-0 Offset, Action Offset Q_a, Imbalance)
# ---------------------------------------------------------------------------


def test_adversarial_constant_layer0_and_action_offset_sheaf_generalization() -> None:
    sc_norm = _make_state_scenario(
        scenario_id="adv_norm", n_base_states=24, anomaly_label=0, seed=101
    )
    sc_corr = _make_state_scenario(
        scenario_id="adv_corr", n_base_states=24, anomaly_label=1, seed=102
    )

    body_dims = {"body_a": 24, "body_b": 32, "body_c": 20}
    # Build pure orthogonal-rotation + huge action lexical offset (+100) + huge Layer-0 offset (+500)
    rng = np.random.default_rng(303)
    n = len(sc_norm.prompts)
    d_lat = 8
    q_rots = [_sample_haar_orthogonal(rng, d_lat) for _ in range(4)]

    # Construct normal embeddings where dst = Q_a src + c_a (pure orthogonal non-identity rotation!)
    h_norm = np.zeros((n, d_lat), dtype=np.float64)
    assert sc_norm.transitions is not None
    for u in sorted({int(x) for x in sc_norm.transitions[:, 0]}):
        h_norm[u] = rng.normal(0.0, 1.0, size=d_lat)
    for u, a, v in sc_norm.transitions.tolist():
        h_norm[v] = h_norm[u] @ q_rots[a].T

    # Corrupt embeddings: independent random vectors for dst.
    h_corr = rng.normal(0.0, 1.0, size=(n, d_lat))

    def _pack_acts(h_lat: np.ndarray, seed_off: int) -> dict[str, dict[float, np.ndarray]]:
        r_loc = np.random.default_rng(seed_off)
        out: dict[str, dict[float, np.ndarray]] = {}
        for bid, dim in body_dims.items():
            w, _ = np.linalg.qr(r_loc.standard_normal((dim, d_lat)))
            # Layer-0: huge +500 offset + low-SNR jitter (no latent signal).
            d0 = 500.0 + r_loc.normal(0.0, 1e-2, size=(n, dim))
            d50 = (h_lat @ w.T) + r_loc.normal(0.0, 0.02, size=(n, dim))
            # Huge +100 action-specific lexical offsets c_0, c_a.
            c_src = r_loc.standard_normal(dim)
            c_src = (c_src / np.linalg.norm(c_src)) * 100.0
            c_a = [
                (v / np.linalg.norm(v)) * 100.0
                for v in (r_loc.standard_normal(dim) for _ in range(4))
            ]
            for idx, p in enumerate(sc_norm.prompts):
                d50[idx] += c_src if p.action_idx is None else c_a[int(p.action_idx)]
            out[bid] = {0.0: d0, 50.0: d50}
        return out

    acts = {
        sc_norm.scenario_id: _pack_acts(h_norm, 401),
        sc_corr.scenario_id: _pack_acts(h_corr, 402),
    }
    folds_norm, _ = build_cv_folds(sc_norm, n_folds=4, seed=5)
    folds_corr, _ = build_cv_folds(sc_corr, n_folds=4, seed=6)
    pools = {
        sc_norm.scenario_id: classify_scenario_pool(sc_norm),
        sc_corr.scenario_id: classify_scenario_pool(sc_corr),
    }
    cfg = ProjectionConfig(
        knn_k=6,
        stalk_dim=8,
        n_action_nulls=6,
        consensus_n_permutations=10,
        seed=9,
    )

    p4 = evaluate_pillar4_sheaf_generalization(
        [sc_norm, sc_corr],
        acts,
        {sc_norm.scenario_id: folds_norm, sc_corr.scenario_id: folds_corr},
        pools,
        config=cfg,
    )
    assert p4["min_train_edge_coverage"] == 1.0
    ns = p4["normal_summary"]
    cs = p4["corrupt_summary"]
    # Verifies exact Q_a transpose orientation & per-action lexical offset removal!
    assert ns["sheaf_orthogonal_cosine"] > 0.95
    assert ns["sheaf_orthogonal_cosine"] > ns["translation_only_cosine"] + 0.50
    assert ns["sheaf_orthogonal_cosine"] > ns["raw_identity_cosine"] + 0.50
    assert ns["sheaf_orthogonal_cosine"] > ns["rewired_action_null_cosine"] + 0.50
    assert cs["sheaf_orthogonal_cosine"] < 0.25
    assert p4["normal_vs_corrupt_auroc"] == 1.0

    # Also verify Pillar 1 under +500 constant Layer-0 offset + deep signal beats d0 cleanly.
    sc_sig = _make_state_scenario(scenario_id="adv_sig", n_base_states=20, seed=111)
    sig_acts = _make_structured_state_embeddings(
        sc_sig,
        body_dims=body_dims,
        seed=112,
        layer0_offset=500.0,
        action_offset_scale=50.0,
    )
    f_sig, _ = build_cv_folds(sc_sig, n_folds=4, seed=113)
    p1 = evaluate_pillar1_depth_readout(
        sc_sig, sig_acts, f_sig, classify_scenario_pool(sc_sig), config=cfg
    )
    assert p1["mean_analysis_depth_ridge_acc"] > p1["mean_layer0_ridge_acc"] + 0.35


def test_class_imbalance_trap_and_chance_normalized_accuracy() -> None:
    # Build imbalanced 3-class QA scenario: 35% class A, 33% class B, 32% class C (N=100).
    cands = ("alpha", "beta", "gamma")
    labels = (["alpha"] * 35) + (["beta"] * 33) + (["gamma"] * 32)
    prompts = tuple(
        ScenarioPrompt(
            anchor_id=i,
            prompt=f"Ex1\nAnswer: alpha\nEx2\nAnswer: beta\nQ{i}\nAnswer:",
            target_answer=lbl,
            candidate_answers=cands,
        )
        for i, lbl in enumerate(labels)
    )
    sc = ScenarioSpec(
        scenario_id="imbalanced_qa",
        family="normal_qa_arith",
        split="fit_normal",
        cluster_label="qa",
        anomaly_label=0,
        is_state_tracking=False,
        algebra_class=None,
        seed=0,
        anchor_ids=np.arange(100, dtype=np.int64),
        prompts=prompts,
        action_labels=None,
        transitions=None,
        n_base_states=None,
        domain_key="qa_imb",
        metadata={},
    )
    info = classify_scenario_pool(sc)
    assert info["pool"] == "secondary_qa_normal"
    assert math.isclose(info["majority_acc"], 0.35, rel_tol=1e-12)
    assert math.isclose(info["uniform_chance_acc"], 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(chance_normalized_accuracy(0.35, info["majority_acc"]), 0.0, abs_tol=1e-12)
    assert math.isclose(chance_normalized_accuracy(1.0, info["majority_acc"]), 1.0, abs_tol=1e-12)

    # Constant degenerate embeddings predict majority class -> normalized accuracy == 0.0.
    folds, _ = build_cv_folds(sc, n_folds=4, seed=0)
    const_x = np.ones((100, 12), dtype=np.float64) * 7.0
    y_idx = np.asarray([cands.index(lbl) for lbl in labels], dtype=np.int64)
    res = fit_predict_dual_ridge_cv(const_x, y_idx, 3, folds)
    assert math.isclose(res["accuracy"], 0.35, abs_tol=1e-12)
    assert math.isclose(
        chance_normalized_accuracy(res["accuracy"], info["majority_acc"]),
        0.0,
        abs_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# 5. Pillar 2 & Pillar 3 Functional + Causal Control Verification
# ---------------------------------------------------------------------------


def test_pillar2_pure_ghost_and_pillar3_lomo_causal_controls() -> None:
    sc = _make_state_scenario(scenario_id="manifold_3b", n_base_states=24, n_classes=4, seed=55)
    folds, ov = build_cv_folds(sc, n_folds=4, seed=56)
    assert ov == 0.0
    pinfo = classify_scenario_pool(sc)

    rng = np.random.default_rng(77)
    n = len(sc.prompts)
    classes = sorted({p.target_answer for p in sc.prompts})
    y_idx = np.asarray([classes.index(p.target_answer) for p in sc.prompts], dtype=np.int64)

    # Shared clean 4-class cluster geometry at d50; orthogonal distractor clusters at d0.
    d_lat = 12
    centers_d50 = np.zeros((4, d_lat), dtype=np.float64)
    for c in range(4):
        centers_d50[c, 3 * c : 3 * c + 3] = 4.0
    h_shared = centers_d50[y_idx] + rng.normal(0.0, 0.35, size=(n, d_lat))

    # Layer-0 groups by arbitrary distractor label independent of y_idx.
    distractor_y = rng.integers(0, 4, size=n)
    centers_d0 = rng.normal(0.0, 4.0, size=(4, d_lat))
    h_l0_shared = centers_d0[distractor_y] + rng.normal(0.0, 0.35, size=(n, d_lat))

    body_dims = {"body_0": 24, "body_1": 30, "body_2": 20}
    # For Pillar 2: all 3 bodies share clean d50 geometry.
    acts_p2: dict[str, dict[float, np.ndarray]] = {}
    for bid, dim in body_dims.items():
        w50, _ = np.linalg.qr(rng.standard_normal((dim, d_lat)))
        w0, _ = np.linalg.qr(rng.standard_normal((dim, d_lat)))
        acts_p2[bid] = {
            0.0: (h_l0_shared @ w0.T) + rng.normal(0.0, 0.1, size=(n, dim)),
            50.0: (h_shared @ w50.T) + rng.normal(0.0, 0.15, size=(n, dim)),
        }

    cfg = ProjectionConfig(
        knn_k=8,
        min_agreement=0.60,
        consensus_n_permutations=15,
        n_graph_nulls=4,
        lomo_default_lambda=2.0,
        lomo_lambda_grid=(0.0, 0.5, 2.0, 4.0),
        seed=17,
    )

    p2 = evaluate_pillar2_pure_ghost(sc, acts_p2, folds, pinfo, config=cfg)
    assert p2["controlled_collapsed"] is False
    assert p2["controlled_harmonic_acc"] > 0.85
    assert p2["inductive_controlled_harmonic_acc"] > 0.80
    assert p2["controlled_harmonic_acc"] > p2["rewired_null_harmonic_acc"] + 0.35
    assert p2["controlled_harmonic_acc"] > p2["layer0_graph_harmonic_acc"] + 0.35
    assert p2["inductive_controlled_harmonic_acc"] > p2["rewired_null_harmonic_acc"] + 0.30

    # For Pillar 3: corrupt target body_0 with heavy independent noise while body_1 & body_2 stay clean.
    acts_p3 = {bid: {d: arr.copy() for d, arr in dmap.items()} for bid, dmap in acts_p2.items()}
    acts_p3["body_0"][50.0] = (
        acts_p2["body_0"][50.0] + rng.normal(0.0, 4.5, size=acts_p2["body_0"][50.0].shape)
    )

    p3 = evaluate_pillar3_lomo_projection(
        sc,
        acts_p3,
        folds,
        pinfo,
        body_families={"body_0": "fam_a", "body_1": "fam_b", "body_2": "fam_c"},
        config=cfg,
    )
    b0_res = p3["per_target_body"]["body_0"]
    assert "body_0" not in b0_res["donor_bodies"]
    assert b0_res["all_donors_cross_family"] is True
    assert b0_res["lomo_controlled_acc"] > b0_res["unprojected_acc"] + 0.15
    assert b0_res["lomo_controlled_acc"] > b0_res["rewired_null_lomo_acc"] + 0.15
    assert b0_res["lomo_controlled_acc"] > b0_res["layer0_graph_lomo_acc"] + 0.15
    assert b0_res["inductive_lomo_controlled_acc"] > b0_res["unprojected_acc"]


# ---------------------------------------------------------------------------
# 6. OFAT Parameter Wiring Tests
# ---------------------------------------------------------------------------


def test_projection_ofat_parameter_wiring() -> None:
    sc = _make_state_scenario(scenario_id="ofat_sc", n_base_states=16, n_classes=4, seed=61)
    folds, _ = build_cv_folds(sc, n_folds=4, seed=62)
    pinfo = classify_scenario_pool(sc)
    acts = _make_structured_state_embeddings(
        sc,
        body_dims={"b0": 20, "b1": 24, "b2": 18},
        seed=63,
        body_noise_scales={"b0": 2.2, "b1": 1.6, "b2": 1.8},
        action_offset_scale=10.0,
    )

    # 1. ridge_alpha OFAT (1e-2 vs 1e4).
    cfg_a_lo = ProjectionConfig(knn_k=6, ridge_alpha=1e-2, consensus_n_permutations=10, n_label_nulls=3)
    cfg_a_hi = ProjectionConfig(knn_k=6, ridge_alpha=1e4, consensus_n_permutations=10, n_label_nulls=3)
    p1_lo = evaluate_pillar1_depth_readout(sc, acts, folds, pinfo, config=cfg_a_lo)
    p1_hi = evaluate_pillar1_depth_readout(sc, acts, folds, pinfo, config=cfg_a_hi)
    assert (
        p1_lo["per_body"]["b0"]["by_depth"]["50"]["selected_alpha_mean"]
        != p1_hi["per_body"]["b0"]["by_depth"]["50"]["selected_alpha_mean"]
    )
    assert p1_lo["mean_analysis_depth_ridge_acc"] != p1_hi["mean_analysis_depth_ridge_acc"]

    # 2. harmonic_gamma OFAT (0.05 vs 20.0) on a noisy partial graph.
    rng = np.random.default_rng(88)
    n = len(sc.prompts)
    w_rand = rng.uniform(0.0, 1.0, size=(n, n))
    w_rand = 0.5 * (w_rand + w_rand.T)
    w_rand[w_rand < 0.85] = 0.0
    np.fill_diagonal(w_rand, 0.0)
    classes = sorted({p.target_answer for p in sc.prompts})
    y_idx = np.asarray([classes.index(p.target_answer) for p in sc.prompts], dtype=np.int64)
    # Bias edges slightly so gamma controls propagation reach.
    for i in range(n):
        for j in range(i + 1, n):
            if y_idx[i] == y_idx[j] and rng.random() < 0.15:
                w_rand[i, j] = w_rand[j, i] = 0.9
    h_lo = decode_harmonic_label_prop(w_rand, y_idx, 4, folds, gamma=0.05)
    h_hi = decode_harmonic_label_prop(w_rand, y_idx, 4, folds, gamma=20.0)
    assert h_lo["accuracy"] != h_hi["accuracy"]

    # 3. lomo_default_lambda OFAT (0.1 vs 10.0).
    cfg_l_lo = ProjectionConfig(
        knn_k=6,
        lomo_default_lambda=0.1,
        lomo_lambda_grid=(0.0, 0.1, 10.0),
        consensus_n_permutations=10,
        n_graph_nulls=2,
    )
    cfg_l_hi = ProjectionConfig(
        knn_k=6,
        lomo_default_lambda=10.0,
        lomo_lambda_grid=(0.0, 0.1, 10.0),
        consensus_n_permutations=10,
        n_graph_nulls=2,
    )
    p3_lo = evaluate_pillar3_lomo_projection(sc, acts, folds, pinfo, config=cfg_l_lo)
    p3_hi = evaluate_pillar3_lomo_projection(sc, acts, folds, pinfo, config=cfg_l_hi)
    assert p3_lo["default_lambda"] == 0.1
    assert p3_hi["default_lambda"] == 10.0
    assert (
        p3_lo["mean_lomo_controlled_acc"] != p3_hi["mean_lomo_controlled_acc"]
        or p3_lo["mean_inductive_lomo_controlled_acc"] != p3_hi["mean_inductive_lomo_controlled_acc"]
    )

    # 4. stalk_dim OFAT (4 vs 16).
    cfg_s4 = ProjectionConfig(knn_k=6, stalk_dim=4, n_action_nulls=3)
    cfg_s16 = ProjectionConfig(knn_k=6, stalk_dim=16, n_action_nulls=3)
    p4_s4 = evaluate_pillar4_sheaf_generalization(
        [sc], {sc.scenario_id: acts}, {sc.scenario_id: folds}, {sc.scenario_id: pinfo}, config=cfg_s4
    )
    p4_s16 = evaluate_pillar4_sheaf_generalization(
        [sc], {sc.scenario_id: acts}, {sc.scenario_id: folds}, {sc.scenario_id: pinfo}, config=cfg_s16
    )
    assert (
        p4_s4["normal_summary"]["sheaf_orthogonal_cosine"]
        != p4_s16["normal_summary"]["sheaf_orthogonal_cosine"]
    )

    # 5. seed OFAT (seed=0 vs seed=99).
    cfg_seed0 = ProjectionConfig(knn_k=6, stalk_dim=8, n_action_nulls=4, seed=0)
    cfg_seed99 = ProjectionConfig(knn_k=6, stalk_dim=8, n_action_nulls=4, seed=99)
    p4_0 = evaluate_pillar4_sheaf_generalization(
        [sc], {sc.scenario_id: acts}, {sc.scenario_id: folds}, {sc.scenario_id: pinfo}, config=cfg_seed0
    )
    p4_99 = evaluate_pillar4_sheaf_generalization(
        [sc], {sc.scenario_id: acts}, {sc.scenario_id: folds}, {sc.scenario_id: pinfo}, config=cfg_seed99
    )
    assert (
        p4_0["normal_summary"]["rewired_action_null_cosine"]
        != p4_99["normal_summary"]["rewired_action_null_cosine"]
    )

    # 6. Config validation rejects lomo_default_lambda missing from lomo_lambda_grid.
    with pytest.raises(ValueError, match="lomo_default_lambda"):
        ProjectionConfig(lomo_default_lambda=3.0, lomo_lambda_grid=(0.0, 1.0))


# ---------------------------------------------------------------------------
# 7. Extreme-Scale Numerical Stability (±1e4 & 1e-4) & Minimal E2E Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_factor", [1e4, -1e4, 1e-4])
def test_extreme_scale_numerical_stability_end_to_end(scale_factor: float) -> None:
    sc_norm = _make_state_scenario(
        scenario_id="e2e_norm", n_base_states=12, anomaly_label=0, seed=201
    )
    sc_corr = _make_state_scenario(
        scenario_id="e2e_corr", n_base_states=12, anomaly_label=1, seed=202
    )
    body_dims = {"m0": 16, "m1": 20, "m2": 14}
    acts = {
        sc_norm.scenario_id: _make_structured_state_embeddings(
            sc_norm,
            body_dims=body_dims,
            seed=203,
            corrupt_transitions=False,
            scale_factor=scale_factor,
        ),
        sc_corr.scenario_id: _make_structured_state_embeddings(
            sc_corr,
            body_dims=body_dims,
            seed=204,
            corrupt_transitions=True,
            scale_factor=scale_factor,
        ),
    }
    n = len(sc_norm.prompts)
    cand_corr = {
        sc_norm.scenario_id: {bid: np.zeros(n, dtype=np.float64) for bid in body_dims},
        sc_corr.scenario_id: {bid: np.zeros(n, dtype=np.float64) for bid in body_dims},
    }
    cfg = ProjectionConfig(
        knn_k=5,
        consensus_n_permutations=10,
        stalk_dim=8,
        n_label_nulls=3,
        n_graph_nulls=2,
        n_action_nulls=3,
        lomo_lambda_grid=(0.0, 1.0, 2.0),
        lomo_default_lambda=1.0,
        seed=11,
    )
    report = run_projection_pilot_analysis(
        [sc_norm, sc_corr],
        acts,
        candidate_correct_by_scenario=cand_corr,
        body_families={"m0": "fam0", "m1": "fam1", "m2": "fam2"},
        config=cfg,
    )
    assert report["analysis_version"] == PROJECTION_ANALYSIS_VERSION
    assert report["gates"]["verdict"] in ("STRONG_GO", "PARTIAL_GO", "PIVOT", "INVALID")
    # Strictly JSON-serializable with zero NaN/Inf.
    raw_json = json.dumps(report, allow_nan=False)
    assert len(raw_json) > 500


# ---------------------------------------------------------------------------
# 8. Honest Pre-Registered Gate Evaluator Tests (All 4 Verdict Branches)
# ---------------------------------------------------------------------------


def test_evaluate_exp17b_gates_all_verdict_branches() -> None:
    base_kwargs: dict[str, Any] = {
        "max_group_overlap_ratio": 0.0,
        "n_primary_state_normal": 16,
        "n_excluded_in_primary": 0,
        "primary_majority_acc": 0.25,
        "p1_d50_ridge_acc": 0.65,
        "p1_d0_ridge_acc": 0.30,
        "p1_native_llm_acc": 0.25,
        "p1_label_permuted_null_acc": 0.25,
        "p2_controlled_harmonic_acc": 0.55,
        "p2_rewired_null_harmonic_acc": 0.25,
        "p2_layer0_graph_harmonic_acc": 0.30,
        "p2_inductive_controlled_harmonic_acc": 0.50,
        "p3_lomo_controlled_acc": 0.70,
        "p3_unprojected_acc": 0.65,
        "p3_rewired_null_lomo_acc": 0.62,
        "p3_layer0_graph_lomo_acc": 0.63,
        "p4_min_train_edge_coverage": 1.0,
        "p4_normal_sheaf_cosine": 0.85,
        "p4_normal_translation_cosine": 0.60,
        "p4_normal_raw_identity_cosine": 0.40,
        "p4_normal_rewired_action_cosine": 0.30,
        "p4_normal_vs_corrupt_auroc": 0.95,
    }

    # STRONG_GO: G1 + all 4 scientific gates pass.
    res_strong = evaluate_exp17b_gates(**base_kwargs)
    assert res_strong["verdict"] == "STRONG_GO"
    assert res_strong["n_scientific_gates_passed"] == 4
    assert all(g["passed"] for g in res_strong["gates"].values())

    # PARTIAL_GO: G1 + 2 scientific gates pass (G2 & G5 pass; G3 & G4 fail).
    kw_partial = dict(base_kwargs)
    kw_partial["p2_controlled_harmonic_acc"] = 0.28  # fails G3
    kw_partial["p3_lomo_controlled_acc"] = 0.60  # fails G4
    res_partial = evaluate_exp17b_gates(**kw_partial)
    assert res_partial["verdict"] == "PARTIAL_GO"
    assert res_partial["n_scientific_gates_passed"] == 2
    assert res_partial["gates"]["E17B-G1"]["passed"] is True
    assert res_partial["gates"]["E17B-G2"]["passed"] is True
    assert res_partial["gates"]["E17B-G3"]["passed"] is False
    assert res_partial["gates"]["E17B-G4"]["passed"] is False
    assert res_partial["gates"]["E17B-G5"]["passed"] is True

    # PIVOT: G1 passes, 0 scientific gates pass.
    kw_pivot = dict(base_kwargs)
    kw_pivot["p1_d50_ridge_acc"] = 0.26
    kw_pivot["p2_controlled_harmonic_acc"] = 0.25
    kw_pivot["p3_lomo_controlled_acc"] = 0.50
    kw_pivot["p4_normal_vs_corrupt_auroc"] = 0.50
    res_pivot = evaluate_exp17b_gates(**kw_pivot)
    assert res_pivot["verdict"] == "PIVOT"
    assert res_pivot["n_scientific_gates_passed"] == 0
    assert res_pivot["gates"]["E17B-G1"]["passed"] is True

    # INVALID: G1 fails due to group overlap leakage, even if all scientific metrics are huge.
    kw_inv_ov = dict(base_kwargs)
    kw_inv_ov["max_group_overlap_ratio"] = 0.05
    res_inv_ov = evaluate_exp17b_gates(**kw_inv_ov)
    assert res_inv_ov["verdict"] == "INVALID"
    assert res_inv_ov["gates"]["E17B-G1"]["passed"] is False

    # INVALID: G1 fails if null exceeds majority + margin.
    kw_inv_null = dict(base_kwargs)
    kw_inv_null["p1_label_permuted_null_acc"] = 0.40
    res_inv_null = evaluate_exp17b_gates(**kw_inv_null)
    assert res_inv_null["verdict"] == "INVALID"
    assert res_inv_null["gates"]["E17B-G1"]["passed"] is False

    # G2 fails cleanly with explicit reason if native_llm_acc is None.
    kw_no_native = dict(base_kwargs)
    kw_no_native["p1_native_llm_acc"] = None
    res_no_native = evaluate_exp17b_gates(**kw_no_native)
    assert res_no_native["gates"]["E17B-G2"]["passed"] is False
    assert res_no_native["gates"]["E17B-G2"]["reason"] == "native_llm_acc_unavailable"
