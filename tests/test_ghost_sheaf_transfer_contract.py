"""Fast contract, AST isolation, feasibility, exact gauge-conjugation, adversarial distortion, OFAT, and E2E tests for ``ghost.probe.sheaf_transfer`` (exp17c)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ghost.probe as ghost_probe
from ghost.core.types import EmbeddingBundle
from ghost.probe import (
    SHEAF_TRANSFER_ANALYSIS_VERSION,
    ScenarioPrompt,
    ScenarioSpec,
    SheafTransferConfig,
    build_cv_folds,
    build_exp17_scenarios,
    classify_scenario_pool,
    conjugate_sheaf_operators,
    evaluate_exp17c_gates,
    evaluate_operator_predictions,
    evaluate_pillar1_s2s_and_uv_dynamics,
    evaluate_pillar2_cross_arch_sheaf_transfer,
    evaluate_pillar3_sheaf_rollout_decoding,
    extract_state_to_state_graph,
    fit_action_sheaf_operators,
    fit_orthogonal_gauge,
    run_sheaf_transfer_pilot_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHEAF_TRANSFER_PATH = REPO_ROOT / "src" / "ghost" / "probe" / "sheaf_transfer.py"


# ---------------------------------------------------------------------------
# Synthetic Group-Action Fixture Helpers (Exact Orthogonal Representation)
# ---------------------------------------------------------------------------


def _sample_haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64)


def _build_cyclic_group_state_scenario(
    *,
    scenario_id: str,
    n_base_states: int = 32,
    algebra_class: str = "commutative",
    anomaly_label: int = 0,
    seed: int = 0,
) -> tuple[ScenarioSpec, list[tuple[int, int, int]], list[int]]:
    """Build a synthetic state-tracking scenario over Z_{n_base_states} with 4 shifts."""
    rng = np.random.default_rng(seed)
    n_actions = 4
    block = 1 + n_actions
    n_nodes = n_base_states * block
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    shifts = (1, 3, 5, 7)
    n_classes = 4
    cands = tuple(f"cls_{c}" for c in range(n_classes))

    prompts: list[ScenarioPrompt] = []
    uv_transitions: list[tuple[int, int, int]] = []
    s2s_transitions: list[tuple[int, int, int]] = []
    state_classes: list[int] = []

    for b in range(n_base_states):
        src_idx = b * block
        base_cls = b % n_classes
        state_classes.append(base_cls)
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_idx,
                prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nNow: State [idx={b}] | Op: none -> cls?\nAnswer:",
                target_answer=cands[base_cls],
                candidate_answers=cands,
                base_state_idx=b,
                action_idx=None,
            )
        )
        for a in range(n_actions):
            dst_idx = src_idx + 1 + a
            next_b = (b + shifts[a]) % n_base_states
            dst_cls = (
                next_b % n_classes
                if anomaly_label == 0
                else int(rng.integers(0, n_classes))
            )
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_idx,
                    prompt=f"Ex1\nAnswer: cls_0\nEx2\nAnswer: cls_1\nNow: State [idx={b}] | Op: shift_{a} -> cls?\nAnswer:",
                    target_answer=cands[dst_cls],
                    candidate_answers=cands,
                    base_state_idx=b,
                    action_idx=a,
                )
            )
            uv_transitions.append((src_idx, a, dst_idx))
            if anomaly_label == 0:
                s2s_transitions.append((src_idx, a, next_b * block))

    metadata: dict[str, Any] = {}
    if anomaly_label == 0:
        metadata["state_to_state_transitions"] = np.asarray(
            s2s_transitions, dtype=np.int64
        )

    sc = ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_logic_corrupt" if anomaly_label == 1 else "normal_comm_state",
        split="eval_anomaly" if anomaly_label == 1 else "fit_normal",
        cluster_label="group_synth",
        anomaly_label=anomaly_label,
        is_state_tracking=True,
        algebra_class="corrupted" if anomaly_label == 1 else algebra_class,
        seed=seed,
        anchor_ids=anchor_ids,
        prompts=tuple(prompts),
        action_labels=("s1", "s3", "s5", "s7"),
        transitions=np.asarray(uv_transitions, dtype=np.int64),
        n_base_states=n_base_states,
        domain_key=f"synth_{scenario_id}",
        metadata=metadata,
    )
    return sc, s2s_transitions, state_classes


def _make_exact_fourier_group_embeddings(
    scenario: ScenarioSpec,
    *,
    body_dims: dict[str, int],
    seed: int = 0,
    corrupt_transitions: bool = False,
    layer0_offset: float = 500.0,
    action_offset_scale: float = 100.0,
    noise_sd: float = 0.0,
    scale_factor: float = 1.0,
    depths: tuple[float, ...] = (0.0, 50.0, 75.0),
) -> tuple[dict[str, dict[float, np.ndarray]], dict[str, np.ndarray]]:
    """Construct exact 8D Fourier orthogonal group representation embedded into distinct ambient dims.

    For state ``b in Z_M``, ``z_b in R^8`` uses 4 harmonic frequencies ``f in {1, 2, 3, 4}``,
    so every shift ``b -> (b + s_a) mod M`` acts as an exact orthogonal block rotation ``Q_a in SO(8)``!
    Moreover, class ``b mod 4`` is linearly decodable directly from frequency ``M / 4`` (included as
    the 4th 2D plane so linear dual-kernel Ridge decodes rolled-out states with ~100% accuracy!).
    """
    rng = np.random.default_rng(seed)
    n = len(scenario.prompts)
    n_base = int(scenario.n_base_states or 0)
    shifts = (1, 3, 5, 7)
    latent_dim = 8

    # Frequencies: 1, 2, 3, and (n_base // 4) so (b mod 4) is exact linear function of plane 3.
    freqs = (1, 2, 3, max(n_base // 4, 4))
    z_base = np.zeros((n_base, latent_dim), dtype=np.float64)
    for b in range(n_base):
        for p, freq in enumerate(freqs):
            ang = 2.0 * math.pi * float(freq * b) / float(n_base)
            amp = 1.0 + 0.15 * float(p)
            z_base[b, 2 * p] = amp * math.cos(ang)
            z_base[b, 2 * p + 1] = amp * math.sin(ang)

    # Full anchor latent vectors (base + 4 action destinations).
    h_latent = np.zeros((n, latent_dim), dtype=np.float64)
    block = 5
    for b in range(n_base):
        src = b * block
        h_latent[src] = z_base[b]
        for a in range(4):
            dst = src + 1 + a
            if corrupt_transitions:
                h_latent[dst] = rng.normal(0.0, 1.5, size=latent_dim)
            else:
                next_b = (b + shifts[a]) % n_base
                h_latent[dst] = z_base[next_b]

    # Orthogonal surface distractor for Layer-0.
    l0_latent = rng.normal(0.0, 1.0, size=(n, latent_dim))

    out: dict[str, dict[float, np.ndarray]] = {}
    cand_correct: dict[str, np.ndarray] = {}

    for bid, dim in sorted(body_dims.items()):
        # Distinct random orthogonal embedding W_body: R^8 -> R^dim (different gauge per body!).
        w_deep, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))
        w_l0, _ = np.linalg.qr(rng.standard_normal((dim, latent_dim)))

        emb_d0 = (
            layer0_offset
            + (l0_latent @ w_l0.T) * 0.4
            + rng.normal(0.0, 0.05, size=(n, dim))
        )
        emb_deep = h_latent @ w_deep.T
        if noise_sd > 0.0:
            emb_deep = emb_deep + rng.normal(0.0, noise_sd, size=(n, dim))

        if action_offset_scale > 0.0:
            c_src = rng.standard_normal(dim)
            c_src = (c_src / float(np.linalg.norm(c_src))) * action_offset_scale
            c_acts = []
            for _ in range(4):
                va = rng.standard_normal(dim)
                c_acts.append((va / float(np.linalg.norm(va))) * action_offset_scale)
            for idx, pr in enumerate(scenario.prompts):
                if pr.action_idx is None:
                    emb_deep[idx] += c_src
                else:
                    emb_deep[idx] += c_acts[int(pr.action_idx)]

        depth_map: dict[float, np.ndarray] = {}
        for d in depths:
            if math.isclose(d, 0.0, abs_tol=1e-9):
                depth_map[d] = emb_d0 * scale_factor
            elif math.isclose(d, 75.0, abs_tol=1e-9):
                depth_map[d] = emb_deep * scale_factor
            else:
                # Intermediate depth mixes deep signal with modest noise.
                mix = 0.75 * emb_deep + 0.25 * rng.normal(0.0, 0.5, size=(n, dim))
                depth_map[d] = mix * scale_factor

        out[bid] = depth_map
        cand_correct[bid] = rng.choice([0.0, 1.0], size=n, p=[0.6, 0.4])

    return out, cand_correct


# ---------------------------------------------------------------------------
# 1. AST Isolation, Zero Bare Asserts, Zero Hardcoding & __all__ Exports
# ---------------------------------------------------------------------------


def test_sheaf_transfer_ast_isolation_zero_bare_asserts_and_exports() -> None:
    src = SHEAF_TRANSFER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SHEAF_TRANSFER_PATH))

    bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(bare_asserts) == 0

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
            ), f"Forbidden import {mod!r}"
            root = mod.split(".")[0]
            if root == "ghost":
                parts = mod.split(".")
                if len(parts) >= 2:
                    assert parts[1] in allowed_ghost_subpkgs
            elif stdlib_names:
                assert root in stdlib_names or root in allowed_third_party

    # Zero hardcoded model names or scenario IDs.
    lower = src.lower()
    for tok in ("qwen", "mamba", "smollm", "gemma", "llama", "mistral", "pythia", "fit_comm_dual"):
        assert tok not in lower, f"Hardcoded token {tok!r} found in sheaf_transfer.py"

    # All public symbols exported in ghost.probe.__all__ alphabetically.
    expected_exports = {
        "SHEAF_TRANSFER_ANALYSIS_VERSION",
        "SheafTransferConfig",
        "conjugate_sheaf_operators",
        "evaluate_exp17c_gates",
        "evaluate_operator_predictions",
        "evaluate_pillar1_s2s_and_uv_dynamics",
        "evaluate_pillar2_cross_arch_sheaf_transfer",
        "evaluate_pillar3_sheaf_rollout_decoding",
        "extract_state_to_state_graph",
        "fit_action_sheaf_operators",
        "fit_orthogonal_gauge",
        "run_sheaf_transfer_pilot_analysis",
    }
    assert expected_exports.issubset(set(ghost_probe.__all__))
    assert ghost_probe.__all__ == sorted(ghost_probe.__all__)
    for sym in expected_exports:
        assert hasattr(ghost_probe, sym)
    assert SHEAF_TRANSFER_ANALYSIS_VERSION == "exp17c_sheaf_transfer_v1"


# ---------------------------------------------------------------------------
# 2. Full 36-Scenario Real exp17 Data-Feasibility Test
# ---------------------------------------------------------------------------


def test_real_exp17_36_scenarios_s2s_graph_and_strict_4fold_coverage() -> None:
    scs = build_exp17_scenarios(n_anchors=160, quick=False, seed=17000)
    assert len(scs) == 36

    primary_count = 0
    for sc in scs:
        pool_info = classify_scenario_pool(sc)
        graph = extract_state_to_state_graph(sc)

        if pool_info["pool"] != "primary_state_normal":
            # Non-state and corrupted scenarios return empty s2s cleanly without crashing.
            assert graph["s2s_edges"].shape == (0, 3)
            assert graph["two_step_non_returning"].shape == (0, 5)
            continue

        primary_count += 1
        edges = graph["s2s_edges"]
        two_nr = graph["two_step_non_returning"]
        assert edges.ndim == 2 and edges.shape[1] == 3 and edges.shape[0] > 0
        assert two_nr.ndim == 2 and two_nr.shape[1] == 5 and two_nr.shape[0] >= 8
        assert graph["base_anchor_indices"].shape == (32,)
        # Verify non-returning strictly excludes u2 == u0, while involution only includes u2 == u0.
        assert bool(np.all(two_nr[:, 0] != two_nr[:, 4]))
        two_inv = graph["two_step_involution"]
        if two_inv.shape[0] > 0:
            assert bool(np.all(two_inv[:, 0] == two_inv[:, 4]))
        assert (
            two_nr.shape[0] + two_inv.shape[0] == graph["two_step_all"].shape[0]
        )

        # Strict 4-fold GroupKFold split: 0.0 overlap & 1.0 train x train edge coverage!
        folds, overlap = build_cv_folds(sc, n_folds=4, seed=0)
        assert overlap == 0.0
        n_actions = len(sc.action_labels)  # type: ignore[arg-type]
        for tr_idx, _te_idx in folds:
            tr_set = set(tr_idx.tolist())
            counts = [0] * n_actions
            for u0, a, u1 in edges.tolist():
                if int(u0) in tr_set and int(u1) in tr_set:
                    counts[int(a)] += 1
            cov = sum(1 for c in counts if c >= 1) / float(n_actions)
            assert cov == 1.0, (
                f"{sc.scenario_id} had train x train s2s coverage {cov} (counts={counts})"
            )

    assert primary_count == 16


# ---------------------------------------------------------------------------
# 3. Exact Orthogonal Gauge Conjugation & 2-Step Group Homomorphism Test
# ---------------------------------------------------------------------------


def test_exact_orthogonal_gauge_conjugation_and_2step_homomorphism() -> None:
    rng = np.random.default_rng(123)
    k = 8
    n_states = 40
    n_actions = 4

    # Construct Donor A's exact orthogonal group action and Haar-rotated Target B in different ambient dims.
    z_a_base = rng.normal(0.0, 1.0, size=(n_states, k))
    r_true = _sample_haar_orthogonal(rng, k)
    z_b_base = z_a_base @ r_true.T

    q_true = np.stack([_sample_haar_orthogonal(rng, k) for _ in range(n_actions)], axis=0)

    # Fit R strictly from base state correspondences.
    r_fit = fit_orthogonal_gauge(z_a_base[:30], z_b_base[:30])
    assert float(np.linalg.norm(r_fit.T @ r_fit - np.eye(k), ord="fro")) < 1e-12
    assert float(np.linalg.norm(r_fit - r_true, ord="fro")) < 1e-11

    # Scale invariance of fit_orthogonal_gauge across 1e-4 .. 1e4.
    for s_a, s_b in ((1e-4, 1e4), (1e4, 1e-4), (1e-4, 1e-4), (1e4, 1e4)):
        r_scaled = fit_orthogonal_gauge(z_a_base[:30] * s_a, z_b_base[:30] * s_b)
        assert float(np.linalg.norm(r_scaled - r_true, ord="fro")) < 1e-10

    # Conjugate operators and verify exact orthogonality & 2-step homomorphism.
    q_hat = conjugate_sheaf_operators(q_true, r_fit)
    for a in range(n_actions):
        assert (
            float(np.linalg.norm(q_hat[a].T @ q_hat[a] - np.eye(k), ord="fro")) < 1e-12
        )
        for b in range(n_actions):
            lhs = q_hat[b] @ q_hat[a]
            rhs = r_fit @ (q_true[b] @ q_true[a]) @ r_fit.T
            assert float(np.linalg.norm(lhs - rhs, ord="fro")) < 1e-11

    # Fit Q_a on Donor A's exact group orbits, conjugate to Target B, and verify > 0.999999 1-step & 2-step cosine.
    src_a_list, dst_a_list, act_list = [], [], []
    for a in range(n_actions):
        src_a_list.append(z_a_base[:30])
        dst_a_list.append(z_a_base[:30] @ q_true[a].T)
        act_list.append(np.full(30, a, dtype=np.int64))
    fit_a = fit_action_sheaf_operators(
        np.vstack(src_a_list),
        np.vstack(dst_a_list),
        np.concatenate(act_list),
        n_actions,
        action_center=False,
    )
    q_hat_from_fit = conjugate_sheaf_operators(fit_a["operators"], r_fit)
    # Held-out states [30:] under 2-step rollout Q_b Q_a on Target B:
    z_b_held = z_b_base[30:]
    z_b_2step_true = (z_a_base[30:] @ q_true[0].T @ q_true[1].T) @ r_true.T
    z_b_2step_pred = z_b_held @ q_hat_from_fit[0].T @ q_hat_from_fit[1].T
    m_2step_exact = evaluate_operator_predictions(
        z_b_2step_pred, z_b_2step_true, z_b_2step_true, np.arange(10, dtype=np.int64)
    )
    assert m_2step_exact["mean_cosine_sim"] > 0.999999

    # End-to-end Pillar 2 transfer test across different ambient dimensions (D_A=24, D_B=40).
    sc, _s2s, _cls = _build_cyclic_group_state_scenario(
        scenario_id="exact_group_z64", n_base_states=64, seed=7
    )
    acts, _cc = _make_exact_fourier_group_embeddings(
        sc,
        body_dims={"body_ssm": 24, "body_tf": 40},
        seed=11,
        layer0_offset=500.0,
        action_offset_scale=0.0,
        noise_sd=0.0,
        depths=(0.0, 75.0),
    )
    cfg = SheafTransferConfig(
        analysis_depth_pct=75.0,
        layer0_depth_pct=0.0,
        uv_stalk_dim=8,
        s2s_stalk_dim=8,
        n_cv_folds=4,
        n_null_trials=6,
        seed=0,
    )
    pool = {sc.scenario_id: classify_scenario_pool(sc)}
    folds = {sc.scenario_id: build_cv_folds(sc, n_folds=4, seed=0)[0]}
    s2s_g = {sc.scenario_id: extract_state_to_state_graph(sc)}

    p2 = evaluate_pillar2_cross_arch_sheaf_transfer(
        [sc],
        {sc.scenario_id: acts},
        folds,
        pool,
        s2s_g,
        depth_pcts=(0.0, 75.0),
        body_families={"body_ssm": "ssm", "body_tf": "transformer"},
        config=cfg,
    )
    cross = p2["by_pair_type"]["cross_family"]
    assert cross["n_pairs"] == 2
    # Exact 1-step & 2-step zero-shot transfer recovers > 0.99 cosine!
    s1 = cross["s2s_1step"]
    s2 = cross["s2s_2step_non_returning"]
    assert s1["transfer_sheaf"]["mean_cosine_sim"] > 0.99
    assert s2["transfer_sheaf"]["mean_cosine_sim"] > 0.99
    assert s1["transfer_sheaf"]["nn_top1_acc"] > 0.99
    assert s2["transfer_sheaf"]["nn_top1_acc"] > 0.99
    # Causal controls drop dramatically!
    for ctrl in ("unaligned_donor", "rewired_action_null", "shuffled_gauge_null", "layer0_donor_transfer"):
        assert s1["transfer_sheaf"]["mean_cosine_sim"] - s1[ctrl]["mean_cosine_sim"] > 0.40
    for ctrl in ("unaligned_donor", "rewired_action_null", "shuffled_gauge_null"):
        assert s2["transfer_sheaf"]["mean_cosine_sim"] - s2[ctrl]["mean_cosine_sim"] > 0.40


# ---------------------------------------------------------------------------
# 4. Adversarial Real-World Distortions (Layer-0 Offset, Action Offset, Extreme Scales)
# ---------------------------------------------------------------------------


def test_adversarial_distortions_and_extreme_scale_invariance() -> None:
    sc, _s2s, _cls = _build_cyclic_group_state_scenario(
        scenario_id="adv_z32", n_base_states=32, seed=21
    )
    cfg = SheafTransferConfig(
        analysis_depth_pct=75.0,
        layer0_depth_pct=0.0,
        uv_stalk_dim=8,
        s2s_stalk_dim=8,
        n_cv_folds=4,
        n_null_trials=4,
        seed=0,
    )
    fams = {"arch_a": "ssm", "arch_b": "transformer"}

    # Compare base scale (1.0) vs extreme scales (1e-4 and 1e4) under +500 Layer-0 & +100 action offsets.
    results_by_scale: dict[float, dict[str, Any]] = {}
    for sf in (1.0, 1e-4, 1e4):
        acts, cc = _make_exact_fourier_group_embeddings(
            sc,
            body_dims={"arch_a": 20, "arch_b": 28},
            seed=33,
            layer0_offset=500.0,
            action_offset_scale=100.0,
            noise_sd=0.02,
            scale_factor=sf,
            depths=(0.0, 75.0),
        )
        res = run_sheaf_transfer_pilot_analysis(
            [sc],
            {sc.scenario_id: acts},
            candidate_correct_by_scenario={sc.scenario_id: cc},
            body_families=fams,
            config=cfg,
        )
        # Strict JSON finiteness check (no NaN/Inf/numpy scalars).
        dumped = json.dumps(res, allow_nan=False)
        assert len(dumped) > 100
        results_by_scale[sf] = res

    ref = results_by_scale[1.0]
    # Action-specific +100 lexical offset removed cleanly on uv: sheaf_orthogonal stays > 0.95!
    uv_an = ref["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["uv_normal"]
    assert uv_an["sheaf_orthogonal"]["mean_cosine_sim"] > 0.95
    assert uv_an["sheaf_orthogonal"]["mean_cosine_sim"] > uv_an["raw_identity"]["mean_cosine_sim"] + 0.50

    # Layer-0 +500 constant offset & surface distractor stays far below d75!
    s2s_d75 = ref["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
    s2s_d0 = ref["pillar1_s2s_and_uv_dynamics"]["at_layer0"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
    assert s2s_d75 > 0.95
    assert s2s_d75 - s2s_d0 > 0.50

    # Scale invariance across 1e-4, 1.0, and 1e4!
    for sf in (1e-4, 1e4):
        cur = results_by_scale[sf]
        cur_s2s = cur["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]
        ref_s2s = ref["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]
        assert abs(cur_s2s["mean_cosine_sim"] - ref_s2s["mean_cosine_sim"]) < 1e-7
        assert abs(cur_s2s["nn_top1_acc"] - ref_s2s["nn_top1_acc"]) < 1e-7

        cur_uv = cur["pillar2_cross_arch_transfer"]["by_pair_type"]["cross_family"]["uv"]["transfer_sheaf"]
        ref_uv = ref["pillar2_cross_arch_transfer"]["by_pair_type"]["cross_family"]["uv"]["transfer_sheaf"]
        assert abs(cur_uv["mean_cosine_sim"] - ref_uv["mean_cosine_sim"]) < 1e-7
        assert abs(cur_uv["nn_top1_acc"] - ref_uv["nn_top1_acc"]) < 1e-7


# ---------------------------------------------------------------------------
# 5. OFAT Config Wiring & Strict Validation Tests
# ---------------------------------------------------------------------------


def test_config_validation_and_ofat_wiring() -> None:
    # Invalid config fields raise explicit ValueError.
    with pytest.raises(ValueError, match="analysis_depth_pct"):
        SheafTransferConfig(analysis_depth_pct=150.0)
    with pytest.raises(ValueError, match="layer0_depth_pct"):
        SheafTransferConfig(layer0_depth_pct=-5.0)
    with pytest.raises(ValueError, match="uv_stalk_dim"):
        SheafTransferConfig(uv_stalk_dim=1)
    with pytest.raises(ValueError, match="s2s_stalk_dim"):
        SheafTransferConfig(s2s_stalk_dim=1)
    with pytest.raises(ValueError, match="n_cv_folds"):
        SheafTransferConfig(n_cv_folds=1)
    with pytest.raises(ValueError, match="n_null_trials"):
        SheafTransferConfig(n_null_trials=0)
    with pytest.raises(ValueError, match="ridge_alpha_grid"):
        SheafTransferConfig(ridge_alpha_grid=())
    with pytest.raises(ValueError, match="seed"):
        SheafTransferConfig(seed=-1)
    with pytest.raises(ValueError, match="gate_min_uv_transfer_retention"):
        SheafTransferConfig(gate_min_uv_transfer_retention=1.5)
    with pytest.raises(ValueError, match="gate_min_rollout_decode_gain_vs_null"):
        SheafTransferConfig(gate_min_rollout_decode_gain_vs_null=-0.1)

    sc, _s2s, _cls = _build_cyclic_group_state_scenario(
        scenario_id="ofat_z32", n_base_states=32, seed=41
    )
    acts, cc = _make_exact_fourier_group_embeddings(
        sc,
        body_dims={"m1": 24, "m2": 32},
        seed=42,
        noise_sd=0.20,
        depths=(0.0, 50.0, 75.0),
    )

    base_cfg = SheafTransferConfig(
        analysis_depth_pct=75.0,
        uv_stalk_dim=10,
        s2s_stalk_dim=8,
        n_cv_folds=4,
        n_null_trials=4,
        seed=0,
    )
    base_res = run_sheaf_transfer_pilot_analysis(
        [sc], {sc.scenario_id: acts}, candidate_correct_by_scenario={sc.scenario_id: cc}, config=base_cfg
    )

    # OFAT 1: analysis_depth_pct 75 -> 50 changes analysis-depth readout & config.
    res_d50 = run_sheaf_transfer_pilot_analysis(
        [sc],
        {sc.scenario_id: acts},
        candidate_correct_by_scenario={sc.scenario_id: cc},
        config=SheafTransferConfig(
            analysis_depth_pct=50.0, uv_stalk_dim=10, s2s_stalk_dim=8, n_null_trials=4, seed=0
        ),
    )
    assert res_d50["config"]["analysis_depth_pct"] == 50.0
    assert (
        res_d50["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
        != base_res["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
    )

    # OFAT 2: s2s_stalk_dim 8 -> 4 changes s2s cosine.
    res_s4 = run_sheaf_transfer_pilot_analysis(
        [sc],
        {sc.scenario_id: acts},
        candidate_correct_by_scenario={sc.scenario_id: cc},
        config=SheafTransferConfig(
            analysis_depth_pct=75.0, uv_stalk_dim=10, s2s_stalk_dim=4, n_null_trials=4, seed=0
        ),
    )
    assert res_s4["config"]["s2s_stalk_dim"] == 4
    assert (
        res_s4["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
        != base_res["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["sheaf_orthogonal"]["mean_cosine_sim"]
    )

    # OFAT 3: uv_stalk_dim 10 -> 4 changes uv cosine.
    res_u4 = run_sheaf_transfer_pilot_analysis(
        [sc],
        {sc.scenario_id: acts},
        candidate_correct_by_scenario={sc.scenario_id: cc},
        config=SheafTransferConfig(
            analysis_depth_pct=75.0, uv_stalk_dim=4, s2s_stalk_dim=8, n_null_trials=4, seed=0
        ),
    )
    assert res_u4["config"]["uv_stalk_dim"] == 4
    assert (
        res_u4["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["uv_normal"]["sheaf_orthogonal"]["mean_cosine_sim"]
        != base_res["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["uv_normal"]["sheaf_orthogonal"]["mean_cosine_sim"]
    )

    # OFAT 4: seed 0 -> 7 changes fold split & null metrics.
    res_s7 = run_sheaf_transfer_pilot_analysis(
        [sc],
        {sc.scenario_id: acts},
        candidate_correct_by_scenario={sc.scenario_id: cc},
        config=SheafTransferConfig(
            analysis_depth_pct=75.0, uv_stalk_dim=10, s2s_stalk_dim=8, n_null_trials=4, seed=7
        ),
    )
    assert res_s7["config"]["seed"] == 7
    assert (
        res_s7["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["rewired_action_null"]["mean_cosine_sim"]
        != base_res["pillar1_s2s_and_uv_dynamics"]["at_analysis_depth"]["s2s_1step"]["rewired_action_null"]["mean_cosine_sim"]
    )


# ---------------------------------------------------------------------------
# 6. Pre-Registered Verdict Branches (STRONG_GO, PARTIAL_GO, PIVOT, INVALID)
# ---------------------------------------------------------------------------


def _passing_gate_kwargs() -> dict[str, Any]:
    return {
        "max_group_overlap_ratio": 0.0,
        "n_primary_state_normal": 16,
        "n_excluded_in_primary": 0,
        "min_train_edge_coverage_s2s": 1.0,
        "min_train_edge_coverage_uv": 1.0,
        # G2 passing
        "s2s_1step_sheaf_cos": 0.72,
        "s2s_1step_identity_cos": 0.20,
        "s2s_1step_rewired_null_cos": 0.10,
        "s2s_1step_layer0_sheaf_cos": 0.15,
        "s2s_2step_sheaf_cos": 0.55,
        "s2s_2step_identity_cos": 0.12,
        "s2s_2step_rewired_null_cos": 0.08,
        # G3 passing
        "uv_transfer_cos": 0.86,
        "uv_unaligned_cos": 0.05,
        "uv_rewired_null_cos": 0.10,
        "uv_shuffled_gauge_cos": 0.12,
        "uv_layer0_donor_cos": 0.15,
        "uv_retention_vs_self": 0.92,
        # G4 passing
        "s2s_1step_transfer_cos": 0.65,
        "s2s_1step_unaligned_cos": 0.02,
        "s2s_1step_rewired_null_cos_transfer": 0.08,
        "s2s_1step_shuffled_gauge_cos": 0.05,
        "s2s_1step_layer0_donor_cos": 0.10,
        "s2s_2step_transfer_cos": 0.45,
        "s2s_2step_unaligned_cos": 0.01,
        "s2s_2step_rewired_null_cos_transfer": 0.05,
        "s2s_2step_shuffled_gauge_cos": 0.04,
        # G5 passing
        "self_rollout_acc": 0.70,
        "transfer_rollout_acc": 0.62,
        "identity_no_rollout_acc": 0.30,
        "rewired_null_rollout_acc": 0.25,
        "layer0_self_rollout_acc": 0.28,
        "layer0_transfer_rollout_acc": 0.27,
        "pair_set_used": "cross_family",
    }


def test_exp17c_all_verdict_branches() -> None:
    # 1. STRONG_GO (all 5 gates pass).
    kw = _passing_gate_kwargs()
    out_strong = evaluate_exp17c_gates(**kw)
    assert out_strong["verdict"] == "STRONG_GO"
    assert out_strong["n_scientific_gates_passed"] == 4
    assert all(g["passed"] for g in out_strong["gates"].values())
    json.dumps(out_strong, allow_nan=False)

    # 2. INVALID when G1 fails (leakage, coverage < 1.0, or NaN metric).
    kw_leak = dict(kw, max_group_overlap_ratio=0.1)
    assert evaluate_exp17c_gates(**kw_leak)["verdict"] == "INVALID"

    kw_cov = dict(kw, min_train_edge_coverage_s2s=0.75)
    assert evaluate_exp17c_gates(**kw_cov)["verdict"] == "INVALID"

    kw_nan = dict(kw, s2s_1step_sheaf_cos=float("nan"))
    res_nan = evaluate_exp17c_gates(**kw_nan)
    assert res_nan["verdict"] == "INVALID"
    assert res_nan["gates"]["E17C-G1"]["passed"] is False
    json.dumps(res_nan, allow_nan=False)

    # 3. PARTIAL_GO when G1=True and G3=True, G5=True WITHOUT G2 or G4!
    kw_partial = dict(
        kw,
        s2s_1step_sheaf_cos=0.05,  # fail G2
        s2s_1step_transfer_cos=0.01,  # fail G4
    )
    out_partial = evaluate_exp17c_gates(**kw_partial)
    assert out_partial["gates"]["E17C-G1"]["passed"] is True
    assert out_partial["gates"]["E17C-G2"]["passed"] is False
    assert out_partial["gates"]["E17C-G3"]["passed"] is True
    assert out_partial["gates"]["E17C-G4"]["passed"] is False
    assert out_partial["gates"]["E17C-G5"]["passed"] is True
    assert out_partial["n_scientific_gates_passed"] == 2
    assert out_partial["verdict"] == "PARTIAL_GO"

    # 4. PIVOT when G1=True and all scientific gates fail.
    kw_pivot = dict(
        kw,
        s2s_1step_sheaf_cos=0.05,
        uv_retention_vs_self=0.20,
        s2s_1step_transfer_cos=0.01,
        self_rollout_acc=0.20,
    )
    out_pivot = evaluate_exp17c_gates(**kw_pivot)
    assert out_pivot["gates"]["E17C-G1"]["passed"] is True
    assert out_pivot["n_scientific_gates_passed"] == 0
    assert out_pivot["verdict"] == "PIVOT"


# ---------------------------------------------------------------------------
# 7. End-to-End Multi-Architecture (SSM + Transformer + Corrupt) Pipeline Test
# ---------------------------------------------------------------------------


def test_end_to_end_multi_arch_sheaf_transfer_pilot_analysis() -> None:
    sc_comm, _, _ = _build_cyclic_group_state_scenario(
        scenario_id="e2e_comm", n_base_states=32, algebra_class="commutative", anomaly_label=0, seed=101
    )
    sc_noncomm, _, _ = _build_cyclic_group_state_scenario(
        scenario_id="e2e_noncomm", n_base_states=32, algebra_class="noncommutative", anomaly_label=0, seed=102
    )
    sc_corrupt, _, _ = _build_cyclic_group_state_scenario(
        scenario_id="e2e_corrupt", n_base_states=32, algebra_class="corrupted", anomaly_label=1, seed=103
    )

    body_dims = {"body_ssm": 20, "body_tf_a": 28, "body_tf_b": 36}
    body_families = {
        "body_ssm": "ssm",
        "body_tf_a": "transformer",
        "body_tf_b": "transformer",
    }

    acts_by_sc: dict[str, dict[str, dict[float, Any]]] = {}
    cc_by_sc: dict[str, dict[str, np.ndarray]] = {}
    for idx, (sc, corrupt) in enumerate(
        [(sc_comm, False), (sc_noncomm, False), (sc_corrupt, True)]
    ):
        a_map, cc_map = _make_exact_fourier_group_embeddings(
            sc,
            body_dims=body_dims,
            seed=200 + idx,
            corrupt_transitions=corrupt,
            layer0_offset=500.0,
            action_offset_scale=100.0,
            noise_sd=0.05,
            depths=(0.0, 50.0, 75.0),
        )
        # Also exercise EmbeddingBundle input path on one body!
        a_map["body_ssm"] = {
            d: EmbeddingBundle("body_ssm", f"d{d:g}", sc.anchor_ids, arr)
            for d, arr in a_map["body_ssm"].items()
        }
        acts_by_sc[sc.scenario_id] = a_map
        cc_by_sc[sc.scenario_id] = cc_map

    cfg = SheafTransferConfig(
        analysis_depth_pct=75.0,
        layer0_depth_pct=0.0,
        uv_stalk_dim=8,
        s2s_stalk_dim=8,
        n_cv_folds=4,
        n_null_trials=4,
        seed=0,
    )
    res = run_sheaf_transfer_pilot_analysis(
        [sc_comm, sc_noncomm, sc_corrupt],
        acts_by_sc,
        candidate_correct_by_scenario=cc_by_sc,
        body_families=body_families,
        config=cfg,
    )

    # Strict JSON finiteness.
    raw_json = json.dumps(res, allow_nan=False)
    parsed = json.loads(raw_json)
    assert parsed["analysis_version"] == SHEAF_TRANSFER_ANALYSIS_VERSION
    assert parsed["body_ids"] == ["body_ssm", "body_tf_a", "body_tf_b"]
    assert parsed["depth_pcts"] == [0.0, 50.0, 75.0]
    assert parsed["pool_summary"]["counts"]["primary_state_normal"] == 2
    assert parsed["pool_summary"]["counts"]["anomaly_state_corrupt"] == 1
    assert parsed["pool_summary"]["max_group_overlap_ratio"] == 0.0

    # s2s graph audit populated.
    audit = parsed["s2s_graph_audit"]
    assert audit["e2e_comm"]["n_s2s_edges"] == 128
    assert audit["e2e_comm"]["min_train_s2s_edges_per_action"] >= 1
    assert audit["e2e_corrupt"]["n_s2s_edges"] == 0

    # Pillar 1: strong s2s 1-step/2-step & corrupt separation AUROC == 1.0.
    p1 = parsed["pillar1_s2s_and_uv_dynamics"]
    assert p1["min_train_edge_coverage_s2s"] == 1.0
    assert p1["min_train_edge_coverage_uv"] == 1.0
    assert p1["at_analysis_depth"]["uv_normal_vs_corrupt_auroc"] == 1.0
    assert p1["by_algebra_class"]["commutative"]["n_scenarios"] == 1
    assert p1["by_algebra_class"]["noncommutative"]["n_scenarios"] == 1

    # Pillar 2: directional pair breakdown populated cleanly.
    p2 = parsed["pillar2_cross_arch_transfer"]
    assert p2["has_cross_family_pairs"] is True
    assert p2["by_pair_type"]["cross_family"]["n_pairs"] == 4
    assert p2["by_pair_type"]["same_family"]["n_pairs"] == 2
    assert p2["by_pair_type"]["ssm_to_transformer"]["n_pairs"] == 2
    assert p2["by_pair_type"]["transformer_to_ssm"]["n_pairs"] == 2
    assert p2["by_pair_type"]["cross_family"]["uv_retention_vs_self"] >= 0.90

    # Pillar 3: end-to-end sheaf rollout decoding achieves high accuracy vs identity & null!
    p3_s1 = parsed["pillar3_rollout_decoding"]["at_analysis_depth"]["s2s_1step"]
    assert p3_s1["self_sheaf_rollout_acc"] > 0.85
    assert p3_s1["cross_arch_transfer_rollout_acc"] > 0.85
    assert p3_s1["self_sheaf_rollout_acc"] > p3_s1["identity_no_rollout_acc"] + 0.30
    assert p3_s1["self_sheaf_rollout_acc"] > p3_s1["rewired_action_null_rollout_acc"] + 0.30
    assert p3_s1["native_llm_acc"] is not None

    # All 5 pre-registered gates pass -> STRONG_GO!
    assert parsed["gates"]["verdict"] == "STRONG_GO"
    assert parsed["gates"]["n_scientific_gates_passed"] == 4
    assert parsed["gates"]["gates"]["E17C-G3"]["pair_set_used"] == "cross_family"
    assert parsed["gates"]["gates"]["E17C-G4"]["pair_set_used"] == "cross_family"


def test_primitive_edge_cases_and_action_center_equivalence() -> None:
    rng = np.random.default_rng(99)
    # Zero / near-zero vectors in evaluate_operator_predictions must not produce NaN/Inf.
    zeros = np.zeros((4, 6), dtype=np.float64)
    gal = rng.normal(size=(5, 6))
    m_zero = evaluate_operator_predictions(zeros, gal[:4], gal, np.arange(4, dtype=np.int64))
    assert all(math.isfinite(v) for v in m_zero.values())
    assert m_zero["mean_cosine_sim"] == 0.0
    assert m_zero["nn_top1_acc"] == 0.0

    # Action-centered fit_action_sheaf_operators removes constant offset and recovers exact Q_a.
    k = 6
    n_e = 20
    q0 = _sample_haar_orthogonal(rng, k)
    q1 = _sample_haar_orthogonal(rng, k)
    x0 = rng.normal(size=(n_e, k)) + 50.0
    x1 = rng.normal(size=(n_e, k)) - 30.0
    y0 = ((x0 - np.mean(x0, axis=0)) @ q0.T) + 120.0
    y1 = ((x1 - np.mean(x1, axis=0)) @ q1.T) - 80.0
    src = np.vstack([x0, x1])
    dst = np.vstack([y0, y1])
    acts = np.array([0] * n_e + [1] * n_e, dtype=np.int64)

    fit = fit_action_sheaf_operators(src, dst, acts, n_actions=2, action_center=True)
    assert fit["edge_coverage"] == 1.0
    assert fit["min_edges_per_action"] == n_e
    assert float(np.linalg.norm(fit["operators"][0] - q0, ord="fro")) < 1e-10
    assert float(np.linalg.norm(fit["operators"][1] - q1, ord="fro")) < 1e-10
    # Verify mu_dst + (x - mu_src) @ Q_a.T reconstructs dst exactly!
    pred0 = fit["mu_dst"][0] + (x0 - fit["mu_src"][0]) @ fit["operators"][0].T
    assert float(np.max(np.abs(pred0 - y0))) < 1e-10
    # Non-orthogonal gauge rejected by conjugate_sheaf_operators.
    with pytest.raises(ValueError, match="orthogonal"):
        conjugate_sheaf_operators(fit["operators"], np.full((k, k), 2.0))
