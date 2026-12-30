"""exp17 Batch A Pre-Colab CPU Feasibility Gate & Synthetic 3-Body Microscope Pilot.

Validates:
1. Full 36-scenario x N=160 (= 5,760 prompts) CPU Feasibility Gate (0.0% overlap,
   edge_coverage == 1.0 on all 20 state-tracking scenarios, algebraic commutativity
   proof, surface-length parity).
2. Full ``src/ghost/probe/`` pipeline on a synthetic heterogeneous 3-body pilot
   (dims 64 / 96 / 80; 2 transformer-family + 1 ssm-family) with planted Layer-0
   surface noise + anisotropy, deep latent manifolds, commuting vs non-commuting
   orthogonal group actions, and topologically disrupted anomalies.
3. Exact atomic ``.safetensors`` + JSON metadata roundtrip (``max_abs_diff == 0.0``).
4. OFAT ablations: preprocessing (``mean_center`` vs ``raw`` vs ``abtt_r1``),
   Layer-0 masking ON vs OFF, action-label permutation null, and
   ``compute_exp17_config_signature`` mutation checks.
5. Optional read-only 6W Atlas auxiliary profile check.

ZERO bare ``assert`` statements; all checks raise explicit ``RuntimeError`` / ``ValueError``.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ghost.core.types import EmbeddingBundle
from ghost.probe import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    MicroscopeConfig,
    analyze_depth_layer_control,
    audit_scenario_suite,
    build_exp17_scenarios,
    compute_exp17_config_signature,
    evaluate_sheaf_commutator,
    load_activation_bundle,
    pack_embedding_bundles_to_tensors,
    preprocess_embeddings,
    run_microscope_analysis,
    save_activation_bundle,
    save_json_atomic,
    unpack_tensors_to_embedding_bundles,
)
from ghost.probe.scenarios import ScenarioSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ATLAS_6W_PATH = (
    REPO_ROOT / "artifacts" / "ghost-atlas-v1" / "track4_ood" / "ood_detector_6world.json"
)
DEFAULT_DEPTH_PCTS: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0, 100.0)
BODY_DIMS: dict[str, int] = {
    "body_a": 64,
    "body_b": 96,
    "body_c": 80,
}
BODY_FAMILIES: dict[str, str] = {
    "body_a": "transformer",
    "body_b": "transformer",
    "body_c": "ssm",
}


def _random_orthonormal_columns(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Return ``(rows, cols)`` with orthonormal rows (when ``rows <= cols``)."""
    mat = rng.standard_normal((cols, rows))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q.T.astype(np.float64, copy=False)  # (rows, cols), q^T q = I_rows


def _commuting_action_rotations(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Build 4 strictly commuting orthogonal matrices in ``SO(dim)`` (2D block rotations)."""
    n_planes = dim // 2
    # Fixed shared orthogonal basis so all 4 block rotations commute identically.
    basis_raw = rng.standard_normal((dim, dim))
    u_basis, _ = np.linalg.qr(basis_raw)

    base_angles = np.array(
        [
            [0.45 + 0.17 * p for p in range(n_planes)],
            [0.95 - 0.11 * p for p in range(n_planes)],
            [-0.60 + 0.21 * p for p in range(n_planes)],
            [1.30 - 0.19 * p for p in range(n_planes)],
        ],
        dtype=np.float64,
    )
    rotations = np.zeros((4, dim, dim), dtype=np.float64)
    for a in range(4):
        blk = np.eye(dim, dtype=np.float64)
        for p in range(n_planes):
            th = float(base_angles[a, p])
            c, s = math.cos(th), math.sin(th)
            blk[2 * p, 2 * p] = c
            blk[2 * p, 2 * p + 1] = -s
            blk[2 * p + 1, 2 * p] = s
            blk[2 * p + 1, 2 * p + 1] = c
        rotations[a] = u_basis @ blk @ u_basis.T
    return rotations


def _noncommuting_action_rotations(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Build 4 strongly non-commuting orthogonal matrices in ``O(dim)``."""
    rotations = np.zeros((4, dim, dim), dtype=np.float64)
    # Use independent Haar orthogonal matrices so ||Q_a Q_b - Q_b Q_a||_F is large.
    for a in range(4):
        raw = rng.standard_normal((dim, dim))
        q, r = np.linalg.qr(raw)
        signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
        rotations[a] = q * signs[None, :]
    return rotations


def _generate_scenario_latent(
    sc: ScenarioSpec,
    latent_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Generate planted deep latent geometry ``(N, latent_dim)`` and base entropy.

    All conditions share comparable per-row L2 energy and cross-body linear SNR so
    global Linear CKA and output entropy remain weak/confounded baselines, while
    local kNN topology (Axis-2 / Self-Atlas) and action-typed transport
    (commutator norm) carry the true structural signal.
    """
    n = sc.n_anchors
    n_planes = latent_dim // 2

    if sc.algebra_class == "commutative" and sc.n_base_states is not None:
        n_base = sc.n_base_states
        # Genuine 2D torus lattice lifted into R^latent_dim with full rank across n_base states.
        grid_a = max(2, int(round(math.sqrt(n_base))))
        grid_b = (n_base + grid_a - 1) // grid_a
        phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        coords_a = np.array(
            [2.0 * math.pi * (i % grid_a) / grid_a + phase_a for i in range(n_base)],
            dtype=np.float64,
        )
        coords_b = np.array(
            [2.0 * math.pi * (i // grid_a) / max(grid_b, 1) + phase_b for i in range(n_base)],
            dtype=np.float64,
        )
        base_z = np.zeros((n_base, latent_dim), dtype=np.float64)
        for p in range(n_planes):
            k1 = (p % 3) + 1
            k2 = (p // 3) + 1
            ang = k1 * coords_a + k2 * coords_b + 0.17 * p
            base_z[:, 2 * p] = np.cos(ang)
            base_z[:, 2 * p + 1] = np.sin(ang)
        # Full-rank conditioning jitter ensures M_a = psi_v^T psi_u is well-conditioned.
        base_z += rng.normal(0.0, 0.25, size=base_z.shape)

        rots = _commuting_action_rotations(latent_dim, rng)
        z = np.zeros((n, latent_dim), dtype=np.float64)
        for b in range(n_base):
            src = b * 5
            z[src] = base_z[b]
            for a in range(4):
                z[src + 1 + a] = base_z[b] @ rots[a].T
        z /= max(float(np.std(z)), 1e-12)
        return z, float(rng.uniform(0.45, 0.65))

    if sc.algebra_class == "noncommutative" and sc.n_base_states is not None:
        n_base = sc.n_base_states
        # Same base-state spectrum as commutative (so Linear CKA cannot cheat via eigenvalue
        # concentration), differing strictly in strongly non-commuting O(latent_dim) actions.
        grid_a = max(2, int(round(math.sqrt(n_base))))
        grid_b = (n_base + grid_a - 1) // grid_a
        phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        coords_a = np.array(
            [2.0 * math.pi * (i % grid_a) / grid_a + phase_a for i in range(n_base)],
            dtype=np.float64,
        )
        coords_b = np.array(
            [2.0 * math.pi * (i // grid_a) / max(grid_b, 1) + phase_b for i in range(n_base)],
            dtype=np.float64,
        )
        base_z = np.zeros((n_base, latent_dim), dtype=np.float64)
        for p in range(n_planes):
            k1 = (p % 3) + 1
            k2 = (p // 3) + 1
            ang = k1 * coords_a + k2 * coords_b + 0.17 * p
            base_z[:, 2 * p] = np.cos(ang)
            base_z[:, 2 * p + 1] = np.sin(ang)
        base_z += rng.normal(0.0, 0.25, size=base_z.shape)

        rots = _noncommuting_action_rotations(latent_dim, rng)
        z = np.zeros((n, latent_dim), dtype=np.float64)
        for b in range(n_base):
            src = b * 5
            z[src] = base_z[b]
            for a in range(4):
                z[src + 1 + a] = base_z[b] @ rots[a].T
        z /= max(float(np.std(z)), 1e-12)
        return z, float(rng.uniform(0.45, 0.65))

    if sc.anomaly_label == 0:
        # Normal QA / Arithmetic: 1D ring + 4 semantic clusters (low intrinsic dim, high struct_z).
        z = np.zeros((n, latent_dim), dtype=np.float64)
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + float(
            rng.uniform(0.0, 2.0 * math.pi)
        )
        cluster_ids = np.arange(n) % 4
        cluster_centers = rng.normal(0.0, 1.4, size=(4, latent_dim))
        for p in range(n_planes):
            freq = 1 + (p % 3)
            z[:, 2 * p] = np.cos(freq * angles + 0.2 * p)
            z[:, 2 * p + 1] = np.sin(freq * angles + 0.2 * p)
        z += 0.65 * cluster_centers[cluster_ids]
        z += rng.normal(0.0, 0.12, size=z.shape)
        z /= max(float(np.std(z)), 1e-12)
        return z, float(rng.uniform(0.45, 0.65))

    # Anomaly scenarios: strong shared rank-2 global trend (so Linear CKA across bodies remains
    # high and overlaps normal scenarios!) while orthogonal local geometry is unstructured.
    g_factors = rng.normal(0.0, 1.0, size=(n, 2))
    g_axes = _random_orthonormal_columns(rng, 2, latent_dim)
    z = 3.2 * (g_factors @ g_axes) + rng.normal(0.0, 0.75, size=(n, latent_dim))
    z /= max(float(np.std(z)), 1e-12)
    return z, float(rng.uniform(0.47, 0.67))


def synthesize_3body_pilot_data(
    scenarios: tuple[ScenarioSpec, ...],
    *,
    latent_dim: int,
    seed: int = 17000,
) -> tuple[
    dict[str, dict[str, dict[float, np.ndarray]]],
    dict[str, dict[str, np.ndarray]],
]:
    """Synthesize heterogeneous 3-body multi-depth activations + output entropies."""
    rng = np.random.default_rng(seed)
    depth_alpha = {
        0.0: 0.00,
        25.0: 0.35,
        50.0: 0.80,
        75.0: 0.96,
        100.0: 0.88,
    }

    # Fixed per-body orthogonal projections and anisotropy shifts (simulating 3 distinct LLMs).
    surf_proj = {
        bid: _random_orthonormal_columns(rng, latent_dim, dim)
        for bid, dim in BODY_DIMS.items()
    }
    deep_proj = {
        bid: _random_orthonormal_columns(rng, latent_dim, dim)
        for bid, dim in BODY_DIMS.items()
    }
    aniso_shifts = {}
    for bid, dim in BODY_DIMS.items():
        v = rng.standard_normal(dim)
        v = (v / np.linalg.norm(v)) * 12.0  # strong anisotropy cone
        aniso_shifts[bid] = v

    activations: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    entropies: dict[str, dict[str, np.ndarray]] = {}

    for s_idx, sc in enumerate(scenarios):
        sc_rng = np.random.default_rng(seed + 1009 + s_idx * 43)
        n = sc.n_anchors

        # Shared Layer-0 surface-token embedding (drives strong Layer-0 raw overlap).
        surf_z = sc_rng.normal(0.0, 1.0, size=(n, latent_dim))
        deep_z, base_ent = _generate_scenario_latent(sc, latent_dim, sc_rng)

        activations[sc.scenario_id] = {}
        entropies[sc.scenario_id] = {}

        # Per-scenario small linear noise variation so CKA has realistic variance across normal tasks.
        base_noise_std = float(sc_rng.uniform(0.05, 0.14))

        for b_idx, (bid, dim) in enumerate(BODY_DIMS.items()):
            activations[sc.scenario_id][bid] = {}
            entropies[sc.scenario_id][bid] = np.clip(
                sc_rng.normal(base_ent + 0.02 * b_idx, 0.08, size=(n,)),
                0.05,
                3.0,
            )
            for d_pct in DEFAULT_DEPTH_PCTS:
                alpha = depth_alpha[d_pct]
                surf_h = surf_z @ surf_proj[bid]
                if sc.anomaly_label == 1 and d_pct >= 50.0:
                    # Add body-independent high-dim local jitter perpendicular to the dominant
                    # rank-2 global subspace: Linear CKA remains high (~0.88-0.96, overlapping
                    # normal!), while local kNN consensus topology degrades sharply.
                    local_jitter = sc_rng.normal(0.0, 0.16, size=(n, dim))
                    deep_h = (deep_z @ deep_proj[bid]) + local_jitter
                else:
                    deep_h = (deep_z @ deep_proj[bid]) + sc_rng.normal(
                        0.0, base_noise_std, size=(n, dim)
                    )
                surf_noise = sc_rng.normal(0.0, 0.06, size=(n, dim))
                h = (
                    (1.0 - alpha) * (surf_h + surf_noise)
                    + alpha * deep_h
                    + aniso_shifts[bid][None, :]
                )
                activations[sc.scenario_id][bid][d_pct] = h.astype(np.float64, copy=False)

    return activations, entropies


def run_ofat_checks(
    sample_scenario: ScenarioSpec,
    sample_activations: dict[str, dict[float, np.ndarray]],
    noncomm_scenario: ScenarioSpec,
    noncomm_activations: dict[str, dict[float, np.ndarray]],
    *,
    knn_k: int,
    n_permutations: int,
    stalk_dim: int,
    n_action_nulls: int,
    seed: int,
) -> dict[str, Any]:
    """Run OFAT wiring checks for preprocessing, Layer-0 mask, action null, and config signature."""
    bundles = {
        bid: {
            d_pct: EmbeddingBundle(
                body_id=bid,
                layer_name=f"depth_{d_pct:g}pct",
                anchor_ids=sample_scenario.anchor_ids,
                embeddings=emb,
            )
            for d_pct, emb in dmap.items()
        }
        for bid, dmap in sample_activations.items()
    }

    rep_centered = analyze_depth_layer_control(
        bundles,
        k=knn_k,
        min_agreement=0.60,
        n_permutations=n_permutations,
        seed=seed,
        preprocess_method="mean_center",
        apply_layer0_mask=True,
        world_id=sample_scenario.scenario_id,
        body_families=BODY_FAMILIES,
    )
    rep_raw = analyze_depth_layer_control(
        bundles,
        k=knn_k,
        min_agreement=0.60,
        n_permutations=n_permutations,
        seed=seed,
        preprocess_method="raw",
        apply_layer0_mask=True,
        world_id=sample_scenario.scenario_id,
        body_families=BODY_FAMILIES,
    )
    rep_abtt = analyze_depth_layer_control(
        bundles,
        k=knn_k,
        min_agreement=0.60,
        n_permutations=n_permutations,
        seed=seed,
        preprocess_method="abtt_r1",
        apply_layer0_mask=True,
        world_id=sample_scenario.scenario_id,
        body_families=BODY_FAMILIES,
    )
    rep_nomask = analyze_depth_layer_control(
        bundles,
        k=knn_k,
        min_agreement=0.60,
        n_permutations=n_permutations,
        seed=seed,
        preprocess_method="mean_center",
        apply_layer0_mask=False,
        world_id=sample_scenario.scenario_id,
        body_families=BODY_FAMILIES,
    )

    d_probe = 75.0
    c_cal = float(rep_centered.steps[d_probe].surface_controlled_cal)
    r_cal = float(rep_raw.steps[d_probe].surface_controlled_cal)
    a_cal = float(rep_abtt.steps[d_probe].surface_controlled_cal)
    nm_cal = float(rep_nomask.steps[d_probe].surface_controlled_cal)
    c_ret = float(rep_centered.steps[d_probe].novel_edge_retention_ratio)
    nm_ret = float(rep_nomask.steps[d_probe].novel_edge_retention_ratio)

    # Config signature OFAT mutations.
    base_kwargs: dict[str, Any] = {
        "model_ids": tuple(sorted(BODY_DIMS.keys())),
        "depth_pcts": DEFAULT_DEPTH_PCTS,
        "n_scenarios": 36,
        "n_anchors": 160,
        "seed": seed,
        "knn_k": knn_k,
        "min_agreement": 0.60,
        "n_permutations": n_permutations,
        "preprocess_method": "mean_center",
        "apply_layer0_mask": True,
        "stalk_dim": 16,
        "n_action_nulls": 25,
        "center_per_action": True,
        "scenario_version": EXP17_SCENARIO_VERSION,
        "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
        "preprocess_version": EXP17_PREPROCESS_VERSION,
    }
    base_sig = compute_exp17_config_signature(**base_kwargs)
    mutations: dict[str, Any] = {
        "model_ids": ("body_a", "body_b", "body_d"),
        "depth_pcts": (0.0, 50.0, 100.0),
        "n_scenarios": 18,
        "n_anchors": 80,
        "seed": seed + 1,
        "knn_k": knn_k + 1,
        "min_agreement": 0.65,
        "n_permutations": n_permutations + 10,
        "preprocess_method": "abtt_r1",
        "apply_layer0_mask": False,
        "stalk_dim": 8,
        "n_action_nulls": 10,
        "center_per_action": False,
        "scenario_version": f"{EXP17_SCENARIO_VERSION}_mutated",
        "bundle_schema_version": f"{EXP17_BUNDLE_SCHEMA_VERSION}_mutated",
        "preprocess_version": f"{EXP17_PREPROCESS_VERSION}_mutated",
    }
    mutated_changed: dict[str, bool] = {}
    for key, val in mutations.items():
        kw = dict(base_kwargs)
        kw[key] = val
        mutated_changed[key] = compute_exp17_config_signature(**kw) != base_sig

    # Action-label permutation null OFAT on paired eval_comm vs eval_noncomm scenarios.
    if sample_scenario.transitions is None or sample_scenario.action_labels is None:
        raise ValueError("sample_scenario must define transitions and action_labels.")
    if noncomm_scenario.transitions is None or noncomm_scenario.action_labels is None:
        raise ValueError("noncomm_scenario must define transitions and action_labels.")
    probe_body = sorted(noncomm_activations.keys())[0]
    c_proc = preprocess_embeddings(
        sample_activations[probe_body][d_probe],
        method="mean_center",
    )
    c_expected_src = [
        idx for idx, p in enumerate(sample_scenario.prompts) if p.action_idx is None
    ]
    c_comm = evaluate_sheaf_commutator(
        world_id=f"{sample_scenario.scenario_id}__ofat_comm",
        anchor_ids=sample_scenario.anchor_ids,
        transitions=sample_scenario.transitions,
        action_labels=sample_scenario.action_labels,
        state_features=c_proc,
        stalk_dim=stalk_dim,
        n_action_nulls=n_action_nulls,
        seed=seed,
        expected_src_indices=c_expected_src,
    )
    nc_proc = preprocess_embeddings(
        noncomm_activations[probe_body][d_probe],
        method="mean_center",
    )
    nc_expected_src = [
        idx for idx, p in enumerate(noncomm_scenario.prompts) if p.action_idx is None
    ]
    nc_comm = evaluate_sheaf_commutator(
        world_id=f"{noncomm_scenario.scenario_id}__ofat_noncomm",
        anchor_ids=noncomm_scenario.anchor_ids,
        transitions=noncomm_scenario.transitions,
        action_labels=noncomm_scenario.action_labels,
        state_features=nc_proc,
        stalk_dim=stalk_dim,
        n_action_nulls=n_action_nulls,
        seed=seed,
        expected_src_indices=nc_expected_src,
    )

    return {
        "probe_scenario_id": sample_scenario.scenario_id,
        "probe_depth_pct": d_probe,
        "preprocess_mean_center_ctrl_cal": c_cal,
        "preprocess_raw_ctrl_cal": r_cal,
        "preprocess_abtt_r1_ctrl_cal": a_cal,
        "delta_mean_center_minus_raw": float(c_cal - r_cal),
        "delta_abtt_r1_minus_mean_center": float(a_cal - c_cal),
        "layer0_mask_on_ctrl_cal": c_cal,
        "layer0_mask_off_ctrl_cal": nm_cal,
        "delta_layer0_mask_on_minus_off": float(c_cal - nm_cal),
        "layer0_mask_on_retention": c_ret,
        "layer0_mask_off_retention": nm_ret,
        "action_permutation_null_ofat": {
            "body_id": probe_body,
            "depth_pct": d_probe,
            "comm_scenario_id": sample_scenario.scenario_id,
            "comm_observed_norm": float(c_comm.commutator_norm),
            "comm_null_mean": float(c_comm.null_mean),
            "comm_z": float(c_comm.commutator_z),
            "comm_ratio": float(c_comm.commutator_ratio),
            "noncomm_scenario_id": noncomm_scenario.scenario_id,
            "noncomm_observed_norm": float(nc_comm.commutator_norm),
            "noncomm_null_mean": float(nc_comm.null_mean),
            "noncomm_z": float(nc_comm.commutator_z),
            "noncomm_ratio": float(nc_comm.commutator_ratio),
            "permutation_destroys_commutativity": bool(
                c_comm.null_mean > c_comm.commutator_norm
                and nc_comm.commutator_norm > c_comm.commutator_norm
                and nc_comm.commutator_ratio > c_comm.commutator_ratio
            ),
        },
        "config_signature_base": base_sig,
        "config_signature_all_mutations_changed": all(mutated_changed.values()),
        "config_signature_mutations": mutated_changed,
    }


def run_pilot(
    *,
    output_dir: Path,
    quick: bool = False,
    seed: int = 17000,
    atlas_6w_json: Path | None = DEFAULT_ATLAS_6W_PATH,
) -> dict[str, Any]:
    """Execute the full pre-Colab CPU feasibility gate + synthetic 3-body pilot."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: ALWAYS run full 36-scenario x N=160 production CPU Feasibility Gate.
    prod_scenarios = build_exp17_scenarios(n_anchors=160, quick=False, seed=seed)
    prod_feasibility = audit_scenario_suite(prod_scenarios, expected_n_anchors=160)

    # Step 2: Synthetic 3-body microscope pilot.
    if quick:
        pilot_scenarios = build_exp17_scenarios(n_anchors=40, quick=True, seed=seed)
        latent_dim = 6
        cfg = MicroscopeConfig(
            knn_k=8,
            min_agreement=0.60,
            n_permutations=80,
            preprocess_method="mean_center",
            apply_layer0_mask=True,
            stalk_dim=6,
            n_action_nulls=15,
            ood_k_neighbors=2,
            ood_n_null_rewires=15,
            ood_scaling_mode="cluster_independent",
            seed=seed,
        )
    else:
        pilot_scenarios = prod_scenarios
        latent_dim = 16
        cfg = MicroscopeConfig(
            knn_k=15,
            min_agreement=0.60,
            n_permutations=120,
            preprocess_method="mean_center",
            apply_layer0_mask=True,
            stalk_dim=16,
            n_action_nulls=25,
            ood_k_neighbors=3,
            ood_n_null_rewires=25,
            ood_scaling_mode="cluster_independent",
            seed=seed,
        )

    activations, entropies = synthesize_3body_pilot_data(
        pilot_scenarios,
        latent_dim=latent_dim,
        seed=seed,
    )

    # Step 3: Atomic safetensors roundtrip check on the first scenario.
    sc0 = pilot_scenarios[0]
    bundles0 = {
        bid: {
            d_pct: EmbeddingBundle(
                body_id=bid,
                layer_name=f"depth_{d_pct:g}pct",
                anchor_ids=sc0.anchor_ids,
                embeddings=activations[sc0.scenario_id][bid][d_pct],
            )
            for d_pct in DEFAULT_DEPTH_PCTS
        }
        for bid in sorted(BODY_DIMS.keys())
    }
    packed_tensors, packed_meta = pack_embedding_bundles_to_tensors(bundles0)
    roundtrip_sig = compute_exp17_config_signature(
        model_ids=tuple(sorted(BODY_DIMS.keys())),
        depth_pcts=DEFAULT_DEPTH_PCTS,
        n_scenarios=len(pilot_scenarios),
        n_anchors=sc0.n_anchors,
        seed=seed,
        knn_k=cfg.knn_k,
        min_agreement=cfg.min_agreement,
        n_permutations=cfg.n_permutations,
        preprocess_method=cfg.preprocess_method,
        apply_layer0_mask=cfg.apply_layer0_mask,
        stalk_dim=cfg.stalk_dim,
        n_action_nulls=cfg.n_action_nulls,
        center_per_action=cfg.center_per_action,
    )
    packed_meta["config_signature"] = roundtrip_sig
    packed_meta["scenario_id"] = sc0.scenario_id

    st_path, meta_path = save_activation_bundle(
        output_dir / "pilot_roundtrip.safetensors",
        packed_tensors,
        packed_meta,
    )
    loaded_tensors, loaded_meta = load_activation_bundle(
        st_path,
        metadata_path=meta_path,
        expected_config_signature=roundtrip_sig,
    )
    unpacked_bundles = unpack_tensors_to_embedding_bundles(loaded_tensors, loaded_meta)

    max_abs_diff = 0.0
    for bid in sorted(BODY_DIMS.keys()):
        for d_pct in DEFAULT_DEPTH_PCTS:
            diff = float(
                np.max(
                    np.abs(
                        bundles0[bid][d_pct].embeddings
                        - unpacked_bundles[bid][d_pct].embeddings
                    )
                )
            )
            if diff > max_abs_diff:
                max_abs_diff = diff
    if max_abs_diff != 0.0:
        raise RuntimeError(
            f"Safetensors roundtrip was not exact: max_abs_diff={max_abs_diff:.3e}."
        )

    # Step 4: Full microscope analysis (with optional 6W Atlas auxiliary profile).
    atlas_path_arg = (
        atlas_6w_json if (atlas_6w_json is not None and atlas_6w_json.is_file()) else None
    )
    microscope_report = run_microscope_analysis(
        pilot_scenarios,
        activations,
        output_entropies_by_scenario=entropies,
        body_families=BODY_FAMILIES,
        atlas_6w_json_path=atlas_path_arg,
        config=cfg,
        strict_scenario_audit=True,
    )

    # Step 5: OFAT ablations on representative eval_normal scenarios.
    eval_sc = next(sc for sc in pilot_scenarios if sc.split == "eval_normal")
    eval_noncomm_sc = next(
        sc
        for sc in pilot_scenarios
        if sc.split == "eval_normal" and sc.algebra_class == "noncommutative"
    )
    ofat_report = run_ofat_checks(
        eval_sc,
        activations[eval_sc.scenario_id],
        eval_noncomm_sc,
        activations[eval_noncomm_sc.scenario_id],
        knn_k=cfg.knn_k,
        n_permutations=cfg.n_permutations,
        stalk_dim=cfg.stalk_dim,
        n_action_nulls=cfg.n_action_nulls,
        seed=seed,
    )

    elapsed_sec = float(time.perf_counter() - t0)
    summary: dict[str, Any] = {
        "experiment": "exp17_llm_pilot",
        "mode": "quick" if quick else "production_pilot",
        "seed": int(seed),
        "elapsed_sec": elapsed_sec,
        "production_36_scenario_feasibility": prod_feasibility,
        "safetensors_roundtrip": {
            "safetensors_path": str(st_path),
            "metadata_path": str(meta_path),
            "n_tensors": len(packed_tensors),
            "max_abs_diff": float(max_abs_diff),
            "exact_zero_diff": bool(max_abs_diff == 0.0),
            "config_signature": roundtrip_sig,
        },
        "ofat_checks": ofat_report,
        "microscope": microscope_report,
    }

    save_json_atomic(output_dir / "summary.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="exp17 Batch A CPU feasibility gate & synthetic 3-body microscope pilot"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/exp17_llm_pilot"),
        help="Directory to write summary.json and pilot_roundtrip.safetensors",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast synthetic pilot (18 scenarios x N=40) after full 36x160 feasibility gate",
    )
    parser.add_argument("--seed", type=int, default=17000, help="Deterministic RNG seed")
    parser.add_argument(
        "--atlas-6w-json",
        type=Path,
        default=DEFAULT_ATLAS_6W_PATH,
        help="Optional read-only path to ood_detector_6world.json",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_pilot(
        output_dir=args.output_dir,
        quick=bool(args.quick),
        seed=int(args.seed),
        atlas_6w_json=args.atlas_6w_json,
    )
    feas = summary["production_36_scenario_feasibility"]
    mic = summary["microscope"]
    gates = mic["gate_evaluation"]
    anom = mic["anomaly_summary"]
    comm = mic["commutator_summary"]
    ofat = summary["ofat_checks"]
    rt = summary["safetensors_roundtrip"]

    print(
        f"[exp17_llm_pilot] mode={summary['mode']} elapsed={summary['elapsed_sec']:.2f}s | "
        f"36x160 feasibility: passed={feas['passed']} prompts={feas['total_prompts']} "
        f"overlap={feas['overlap_ratio']:.4f} min_edge_cov={feas['min_edge_coverage']:.4f} "
        f"len_ratio=[{feas['min_paired_length_ratio']:.3f}, {feas['max_paired_length_ratio']:.3f}]"
    )
    print(
        f"[exp17_llm_pilot] safetensors max_abs_diff={rt['max_abs_diff']:.1e} | "
        f"verdict={gates['verdict']} ({gates['gates_passed_count']}/{gates['gates_total_count']})"
    )
    print(
        f"[exp17_llm_pilot] anomaly AUROC: self_atlas={anom['self_atlas_ood_ratio_auroc']:.4f} "
        f"axis2_neg_z={anom['axis2_neg_struct_z_auroc']:.4f} "
        f"best_ghost={anom['best_ghost_anomaly_auroc']:.4f} vs "
        f"baseline_cka={anom['baseline_bidir_linear_cka_auroc']:.4f} "
        f"baseline_ent={anom['baseline_output_entropy_auroc']:.4f}"
    )
    print(
        f"[exp17_llm_pilot] comm AUROC: norm={comm['commutator_norm_auroc']:.4f} "
        f"(noncomm={comm['mean_noncomm_norm']:.3f} vs comm={comm['mean_comm_norm']:.3f}) "
        f"vs baseline={comm['best_baseline_auroc']:.4f} "
        f"[eval_only_norm={comm['eval_commutator_norm_auroc']:.4f}]"
    )
    act_null = ofat["action_permutation_null_ofat"]
    print(
        f"[exp17_llm_pilot] OFAT: mean_center-raw={ofat['delta_mean_center_minus_raw']:+.4f} "
        f"mask_on-off={ofat['delta_layer0_mask_on_minus_off']:+.4f} "
        f"ret_on={ofat['layer0_mask_on_retention']:.3f} "
        f"act_null(comm={act_null['comm_observed_norm']:.3f}->null={act_null['comm_null_mean']:.3f}, "
        f"noncomm={act_null['noncomm_observed_norm']:.3f}, ratio_c={act_null['comm_ratio']:.2f} vs nc={act_null['noncomm_ratio']:.2f}) "
        f"sig_mutations_ok={ofat['config_signature_all_mutations_changed']}"
    )


if __name__ == "__main__":
    main()
