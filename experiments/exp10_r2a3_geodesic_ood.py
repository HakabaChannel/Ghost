"""Batch R2-A.3 Global Geodesic Two-Block OOD, ew_* False-OOD Blocking & R-1 LOWO Verification.

Resolves the two structural gaps found in the Batch R2-A.2 audit using a 100%
domain-agnostic, strictly node-permutation-invariant, zero-cheat algorithm:
  1. Deterministic 15D global geodesic features (``extract_ghost_geodesic_vector``)
     integrated as an independent second block (``block_aggregation="max_block"``).
  2. Structural elimination of edge-weight false OOD (``include_edge_weights=False``),
     making OOD detection bit-invariant to consensus body count (2-body vs 3-body).

Keeps the exact same 3-world Atlas (18 graphs, INCLUDING ``lorenz_rho26p00``),
Known Holdout (6 graphs), Maze 3 regimes (``braid in {0.0, 0.15, 0.50}``,
``grid_size=32``, ``n_landmarks=8``, ``k=10``, ``min_agreement=0.66``), and
18 Rewired Null graphs as ``exp10_r2a2_resolution.py``.

Usage:
    python experiments/exp10_r2a3_geodesic_ood.py --quick --output-dir /tmp/exp10_r2a3_quick
    python experiments/exp10_r2a3_geodesic_ood.py --output-dir artifacts/exp10_maze_ood
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.bodies import HistorySeqBody, VisionCNNBody, compute_regression_metrics
from ghost.bodies.registry import (
    compute_standardization_stats,
    seed_everything,
    to_float32_tensor,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import (
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    ObservationView,
    assert_disjoint_anchor_sets,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    OutputHead,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    load_canonical_trunk_safetensors,
    make_rewired_null_ghost,
)
from ghost.worlds.lorenz import LorenzParams, LorenzWorld
from ghost.worlds.maze import MazeParams, MazeWorld
from ghost.worlds.modular import ModularArithWorld
from ghost.worlds.pendulum import PendulumParams, PendulumWorld

EXP09_DIR = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd"
EXP09_CORPUS_DIR = EXP09_DIR / "corpus"
EXP09_MANIFEST_PATH = EXP09_CORPUS_DIR / "corpus_manifest.json"
R2A2_BASELINE_PATH = (
    _REPO_ROOT / "artifacts" / "exp10_maze_ood" / "r2a2_resolution_diagnostics.json"
)

TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
ADAPTER_SEED_CONTINUOUS_3D = 1001
ADAPTER_SEED_MODULAR = 1002
ADAPTER_SEED_MAZE_SYMBOLIC = 1003

MAZE_GRID_SIZE = 32
MAZE_BRAID_RATIOS: tuple[float, ...] = (0.0, 0.15, 0.50)
MAZE_SEED = 42
MAZE_K = 10
METRIC = "cosine"
CONSENSUS_MIN_AGREEMENT = 0.66
R1_WORLDS: tuple[str, ...] = ("pendulum", "lorenz", "modular")


def _snapshot_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _verify_adapter_frozen(
    model: CanonicalTrunkModel,
    before_state: Mapping[str, torch.Tensor],
) -> bool:
    after_state = model.input_adapter.state_dict()
    if set(before_state.keys()) != set(after_state.keys()):
        return False
    for key, prev_tensor in before_state.items():
        if not torch.equal(prev_tensor, after_state[key]):
            return False
    if model.input_adapter.proj.weight.requires_grad:
        return False
    if model.input_adapter.proj.weight.grad is not None:
        return False
    if model.input_adapter.proj.bias is not None:
        if model.input_adapter.proj.bias.requires_grad:
            return False
        if model.input_adapter.proj.bias.grad is not None:
            return False
    return True


def _chart_to_ghost_graph(chart: LocalChart, world_id: str) -> GhostGraph:
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(chart.n_anchors):
        for j_idx in range(chart.k):
            w = float(chart.weights[i, j_idx])
            if w > 0.0:
                edges.append((i, int(chart.neighbors[i, j_idx])))
                weights.append(w)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=chart.anchor_ids,
        source_ids=(chart.source_id,),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )


def _ghost_to_local_chart(ghost: GhostGraph, source_id: str) -> LocalChart:
    n = ghost.n_anchors
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
        u, v = int(u_raw), int(v_raw)
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        adj_lists[u].append((v, float(w_raw)))

    max_deg = max(1, max((len(lst) for lst in adj_lists), default=1))
    k_val = min(max_deg, n - 1)
    neighbors = np.empty((n, k_val), dtype=np.int64)
    weights = np.zeros((n, k_val), dtype=np.float64)
    for i in range(n):
        used = {i}
        col = 0
        for dst, w in adj_lists[i][:k_val]:
            neighbors[i, col] = dst
            weights[i, col] = w
            used.add(dst)
            col += 1
        cand = 0
        while col < k_val:
            if cand not in used:
                neighbors[i, col] = cand
                weights[i, col] = 0.0
                used.add(cand)
                col += 1
            cand += 1
    return LocalChart(
        source_id=source_id,
        layer_name="consensus_ghost",
        anchor_ids=ghost.anchor_ids,
        k=k_val,
        neighbors=neighbors,
        weights=weights,
    )


def _build_canonical_maze_model(
    input_dim: int,
    output_dim: int,
    *,
    init_seed: int,
) -> CanonicalTrunkModel:
    seed_everything(init_seed)
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=ADAPTER_SEED_MAZE_SYMBOLIC,
        use_input_norm=True,
    )
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        output_dim,
        task_type="regression",
        use_target_norm=True,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    model.eval()
    return model


def _extract_canonical_bundles(
    model: CanonicalTrunkModel,
    body_id: str,
    view: ObservationView,
) -> dict[str, EmbeddingBundle]:
    model.eval()
    with torch.no_grad():
        x_t = to_float32_tensor(np.asarray(view.data, dtype=np.float32))
        _, feats = model.forward_with_features(x_t)
    bundles: dict[str, EmbeddingBundle] = {}
    for lname in ("layer_1", "layer_2", "latent"):
        arr = feats[lname].detach().cpu().to(dtype=torch.float64).numpy()
        bundles[lname] = EmbeddingBundle(
            body_id=body_id,
            layer_name=lname,
            anchor_ids=view.anchor_ids,
            embeddings=arr,
        )
    return bundles


def _predict_canonical(model: CanonicalTrunkModel, view: ObservationView) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x_t = to_float32_tensor(np.asarray(view.data, dtype=np.float32))
        preds = model(x_t).detach().cpu().to(dtype=torch.float64).numpy()
    return preds


def _train_canonical_regressor(
    model: CanonicalTrunkModel,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> None:
    seed_everything(seed)
    x_np = np.asarray(inputs, dtype=np.float32)
    y_np = np.asarray(targets, dtype=np.float32)

    t_mean, t_std = compute_standardization_stats(y_np)
    model.output_head.set_target_stats(t_mean, t_std)
    y_norm_np = (y_np - t_mean[None, :]) / t_std[None, :]

    x_t = to_float32_tensor(x_np)
    y_norm_t = to_float32_tensor(y_norm_np)
    n = int(x_t.shape[0])

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    model.input_adapter.eval()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_t.index_select(0, idx)
            yb = y_norm_t.index_select(0, idx)
            pred_norm = model.forward_normalized(xb)
            loss = torch.mean((pred_norm - yb) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()
        scheduler.step()
    model.eval()


def _build_3world_atlas_and_holdout_ghosts(
    *,
    quick: bool,
) -> tuple[list[GhostGraph], list[str], list[GhostGraph], list[str]]:
    """Build identical 3-world Atlas (18 Ghosts, including lorenz_rho26p00) and Holdout Known (6 Ghosts)."""
    manifest = json.loads(EXP09_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries_by_dom: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["entries"]:
        entries_by_dom.setdefault(str(entry["domain"]), []).append(entry)

    n_perm = 20 if quick else 80
    atlas_graphs: list[GhostGraph] = []
    atlas_labels: list[str] = []
    holdout_graphs: list[GhostGraph] = []
    holdout_labels: list[str] = []

    def _trunk_latent_chart(
        trunk: CanonicalMLPTrunk,
        view: ObservationView,
        *,
        input_dim: int,
        adapter_seed: int,
        use_input_norm: bool,
        k: int,
        body_id: str,
    ) -> LocalChart:
        adapter = build_frozen_orthogonal_input_adapter(
            input_dim,
            TRUNK_CFG.trunk_in_dim,
            seed=adapter_seed,
            use_input_norm=use_input_norm,
        )
        x_np = np.asarray(view.data, dtype=np.float32)
        if use_input_norm:
            mu, sd = compute_standardization_stats(x_np)
            adapter.set_input_stats(mu, sd)
        adapter.eval()
        trunk.eval()
        with torch.no_grad():
            x_t = to_float32_tensor(x_np)
            h_in = adapter(x_t)
            _, feats = trunk.forward_with_features(h_in)
            lat = feats["latent"].detach().cpu().to(dtype=torch.float64).numpy()
        bundle = EmbeddingBundle(
            body_id=body_id,
            layer_name="latent",
            anchor_ids=view.anchor_ids,
            embeddings=lat,
        )
        return build_local_chart(bundle, k=k, metric=METRIC)

    # 1. Pendulum (6 parameter values x 2 seeds = 12 trunks) -> 6 Atlas + 2 Holdout
    pend_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["pendulum"]:
        pend_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for p_idx, (length_val, pair) in enumerate(sorted(pend_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = PendulumWorld(params=PendulumParams(length=length_val), world_id=pair[0]["world_id"])
        a_atlas = world.sample_anchors(160, seed=5000 + p_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
        cons = extract_consensus_ghost(world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=5100 + p_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Pendulum Atlas ghost for L={length_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("pendulum")

        if p_idx < 2:
            a_ho = world.sample_anchors(160, seed=5500 + p_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
            cons_ho = extract_consensus_ghost(world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=5600 + p_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Pendulum Holdout ghost for L={length_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("pendulum")

    # 2. Lorenz (6 parameter values x 2 seeds = 12 trunks) -> 6 Atlas + 2 Holdout
    lor_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["lorenz"]:
        lor_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for l_idx, (rho_val, pair) in enumerate(sorted(lor_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = LorenzWorld(params=LorenzParams(rho=rho_val), world_id=pair[0]["world_id"])
        a_atlas = world.sample_anchors(160, seed=6000 + l_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
        cons = extract_consensus_ghost(world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=6100 + l_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Lorenz Atlas ghost for rho={rho_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("lorenz")

        if l_idx < 2:
            a_ho = world.sample_anchors(160, seed=6500 + l_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
            cons_ho = extract_consensus_ghost(world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=6600 + l_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Lorenz Holdout ghost for rho={rho_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("lorenz")

    # 3. Modular Z_59 (12 trunks -> 6 pairs) -> 6 Atlas + 2 Holdout
    mod_entries = sorted(entries_by_dom["modular"], key=lambda x: str(x["body_id"]))
    mod_world = ModularArithWorld(p=59, operation="add")
    for m_idx in range(6):
        e0, e1 = mod_entries[2 * m_idx], mod_entries[2 * m_idx + 1]
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e0["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e1["safetensors_file"])
        a_atlas = mod_world.sample_anchors(240, seed=7000 + m_idx)
        v_atlas = mod_world.render_views(a_atlas)["onehot"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e0["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e1["body_id"])
        cons = extract_consensus_ghost(mod_world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=7100 + m_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Modular Atlas ghost pair {m_idx}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("modular")

        if m_idx < 2:
            a_ho = mod_world.sample_anchors(240, seed=7500 + m_idx)
            v_ho = mod_world.render_views(a_ho)["onehot"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e0["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e1["body_id"])
            cons_ho = extract_consensus_ghost(mod_world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=7600 + m_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Modular Holdout ghost pair {m_idx}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("modular")

    return atlas_graphs, atlas_labels, holdout_graphs, holdout_labels


def _quadrant_counts(results: Sequence[Any]) -> dict[str, int]:
    counts = {
        "known_in_atlas": 0,
        "unknown_frontier": 0,
        "broken_noise": 0,
        "degenerate_in_range": 0,
    }
    for r in results:
        counts[r.quadrant] += 1
    return counts


def _evaluate_variant(
    *,
    cfg: TwoAxisOODConfig,
    atlas_graphs: Sequence[GhostGraph],
    atlas_labels: Sequence[str],
    holdout_graphs: Sequence[GhostGraph],
    holdout_labels: Sequence[str],
    maze_keys: Sequence[str],
    maze_graphs: Sequence[GhostGraph],
    maze_gt_graphs: Sequence[GhostGraph],
    noise_graphs: Sequence[GhostGraph],
    noise_tags: Sequence[str],
    include_full_per_item: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    detector = TwoAxisOODDetector(cfg).fit(atlas_graphs, cluster_labels=atlas_labels)

    known_results = detector.score_batch(holdout_graphs, seed_offset=100)
    maze_results = detector.score_batch(maze_graphs, seed_offset=2000)
    maze_gt_results = detector.score_batch(maze_gt_graphs, seed_offset=3500)
    noise_results = detector.score_batch(noise_graphs, seed_offset=5000)

    auroc_axis1_ratio = TwoAxisOODDetector.compute_auroc(
        [r.atlas_ood_ratio for r in maze_results],
        [r.atlas_ood_ratio for r in known_results],
    )
    auroc_axis1_dist = TwoAxisOODDetector.compute_auroc(
        [r.atlas_nearest_k_rms_dist for r in maze_results],
        [r.atlas_nearest_k_rms_dist for r in known_results],
    )
    auroc_axis2_maze = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in maze_results],
        [r.struct_z_score for r in noise_results],
    )
    auroc_axis2_all = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in (known_results + maze_results)],
        [r.struct_z_score for r in noise_results],
    )

    noise_z_scores = [float(r.struct_z_score) for r in noise_results]
    max_noise_z = float(max(noise_z_scores))
    max_noise_tag = str(noise_tags[int(np.argmax(noise_z_scores))])

    out: dict[str, Any] = {
        "elapsed_sec": float(time.perf_counter() - t0),
        "config": cfg.to_dict(),
        "atlas_size": int(detector.atlas_size),
        "feature_dim": int(detector.feature_dim),
        "loo_stats": detector.loo_stats,
        "geo_loo_stats": detector.geo_loo_stats,
        "per_cluster_thresholds": {
            k: float(v) for k, v in detector.per_cluster_thresholds.items()
        },
        "geo_per_cluster_thresholds": None
        if detector.geo_per_cluster_thresholds is None
        else {k: float(v) for k, v in detector.geo_per_cluster_thresholds.items()},
        "auroc": {
            "axis1_ood_ratio_maze_vs_known_holdout": float(auroc_axis1_ratio),
            "axis1_nearest_k_dist_maze_vs_known_holdout": float(auroc_axis1_dist),
            "axis2_maze_vs_rewired_null": float(auroc_axis2_maze),
            "axis2_all_structured_vs_rewired_null": float(auroc_axis2_all),
        },
        "quadrant_counts": {
            "known_in_atlas_holdout": _quadrant_counts(known_results),
            "unknown_frontier_maze": _quadrant_counts(maze_results),
            "unknown_frontier_maze_gt": _quadrant_counts(maze_gt_results),
            "broken_noise_rewired": _quadrant_counts(noise_results),
        },
        "broken_noise_diagnostics": {
            "max_struct_z_score": max_noise_z,
            "max_struct_z_tag": max_noise_tag,
            "n_false_positives": int(sum(1 for r in noise_results if r.is_structured)),
            "n_total": int(len(noise_results)),
        },
        "maze_summary": {
            k: {
                "atlas_ood_ratio": float(r.atlas_ood_ratio),
                "local_block_ood_ratio": float(r.local_block_ood_ratio),
                "geodesic_block_ood_ratio": None
                if r.geodesic_block_ood_ratio is None
                else float(r.geodesic_block_ood_ratio),
                "dominant_atlas_block": str(r.dominant_atlas_block),
                "closest_cluster": r.closest_cluster,
                "is_ood_atlas": bool(r.is_ood_atlas),
                "struct_z_score": float(r.struct_z_score),
                "is_structured": bool(r.is_structured),
                "quadrant": str(r.quadrant),
                "top_atlas_drivers": [[n, float(v)] for n, v in r.top_atlas_drivers],
            }
            for k, r in zip(maze_keys, maze_results)
        },
        "maze_gt_summary": {
            k: {
                "atlas_ood_ratio": float(r.atlas_ood_ratio),
                "local_block_ood_ratio": float(r.local_block_ood_ratio),
                "geodesic_block_ood_ratio": None
                if r.geodesic_block_ood_ratio is None
                else float(r.geodesic_block_ood_ratio),
                "dominant_atlas_block": str(r.dominant_atlas_block),
                "closest_cluster": r.closest_cluster,
                "is_ood_atlas": bool(r.is_ood_atlas),
                "struct_z_score": float(r.struct_z_score),
                "is_structured": bool(r.is_structured),
                "quadrant": str(r.quadrant),
            }
            for k, r in zip(maze_keys, maze_gt_results)
        },
        "known_holdout_summary": [
            {
                "label": str(lbl),
                "atlas_ood_ratio": float(r.atlas_ood_ratio),
                "local_block_ood_ratio": float(r.local_block_ood_ratio),
                "geodesic_block_ood_ratio": None
                if r.geodesic_block_ood_ratio is None
                else float(r.geodesic_block_ood_ratio),
                "dominant_atlas_block": str(r.dominant_atlas_block),
                "closest_cluster": r.closest_cluster,
                "is_ood_atlas": bool(r.is_ood_atlas),
                "quadrant": str(r.quadrant),
            }
            for lbl, r in zip(holdout_labels, known_results)
        ],
    }

    if include_full_per_item:
        out["per_item"] = {
            "known_holdout": [
                {"label": lbl, **res.to_dict()} for lbl, res in zip(holdout_labels, known_results)
            ],
            "maze_regimes": {
                k: res.to_dict() for k, res in zip(maze_keys, maze_results)
            },
            "maze_gt_reference": {
                k: res.to_dict() for k, res in zip(maze_keys, maze_gt_results)
            },
            "broken_noise": [
                {"tag": tag, **res.to_dict()} for tag, res in zip(noise_tags, noise_results)
            ],
        }
    return out


def _run_r1_lowo_suite(
    *,
    k_neighbors: int,
    n_null_rewires: int,
    atlas_graphs: Sequence[GhostGraph],
    atlas_labels: Sequence[str],
    holdout_graphs: Sequence[GhostGraph],
    holdout_labels: Sequence[str],
) -> dict[str, Any]:
    """Run Leave-One-World-Out across the 3 R-1 worlds (pendulum, lorenz, modular)."""
    cfg = TwoAxisOODConfig(
        k_neighbors=k_neighbors,
        n_null_rewires=n_null_rewires,
        threshold_mode="cluster_robust",
        include_edge_weights=False,
        include_geodesic_block=True,
        block_aggregation="max_block",
        seed=42,
    )
    per_world: dict[str, Any] = {}
    all_pass = True
    for w_idx, held_out_world in enumerate(R1_WORLDS):
        sub_atlas = [g for g, lbl in zip(atlas_graphs, atlas_labels) if lbl != held_out_world]
        sub_labels = [lbl for lbl in atlas_labels if lbl != held_out_world]
        known_ho = [g for g, lbl in zip(holdout_graphs, holdout_labels) if lbl != held_out_world]
        known_ho_labels = [lbl for lbl in holdout_labels if lbl != held_out_world]
        unk_ho = [g for g, lbl in zip(holdout_graphs, holdout_labels) if lbl == held_out_world]
        unk_ho_labels = [lbl for lbl in holdout_labels if lbl == held_out_world]

        det = TwoAxisOODDetector(cfg).fit(sub_atlas, cluster_labels=sub_labels)
        known_res = det.score_batch(known_ho, seed_offset=100 + w_idx * 1000)
        unk_res = det.score_batch(unk_ho, seed_offset=500 + w_idx * 1000)

        auroc_ratio = TwoAxisOODDetector.compute_auroc(
            [r.atlas_ood_ratio for r in unk_res],
            [r.atlas_ood_ratio for r in known_res],
        )
        known_ok = sum(1 for r in known_res if r.quadrant == "known_in_atlas")
        unk_ok = sum(1 for r in unk_res if r.quadrant == "unknown_frontier")
        world_pass = bool(
            auroc_ratio >= 0.95
            and known_ok == len(known_ho)
            and unk_ok == len(unk_ho)
        )
        if not world_pass:
            all_pass = False

        per_world[held_out_world] = {
            "held_out_world": held_out_world,
            "train_worlds": sorted(set(sub_labels)),
            "auroc_ood_ratio": float(auroc_ratio),
            "known_in_atlas_count": int(known_ok),
            "known_total": int(len(known_ho)),
            "unknown_frontier_count": int(unk_ok),
            "unknown_total": int(len(unk_ho)),
            "pass_a3_g1": world_pass,
            "known_items": [
                {
                    "label": lbl,
                    "atlas_ood_ratio": float(r.atlas_ood_ratio),
                    "local_block_ood_ratio": float(r.local_block_ood_ratio),
                    "geodesic_block_ood_ratio": None
                    if r.geodesic_block_ood_ratio is None
                    else float(r.geodesic_block_ood_ratio),
                    "dominant_atlas_block": str(r.dominant_atlas_block),
                    "closest_cluster": r.closest_cluster,
                    "struct_z_score": float(r.struct_z_score),
                    "quadrant": str(r.quadrant),
                }
                for lbl, r in zip(known_ho_labels, known_res)
            ],
            "unknown_items": [
                {
                    "label": lbl,
                    "atlas_ood_ratio": float(r.atlas_ood_ratio),
                    "local_block_ood_ratio": float(r.local_block_ood_ratio),
                    "geodesic_block_ood_ratio": None
                    if r.geodesic_block_ood_ratio is None
                    else float(r.geodesic_block_ood_ratio),
                    "dominant_atlas_block": str(r.dominant_atlas_block),
                    "closest_cluster": r.closest_cluster,
                    "struct_z_score": float(r.struct_z_score),
                    "quadrant": str(r.quadrant),
                    "top_atlas_drivers": [[n, float(v)] for n, v in r.top_atlas_drivers],
                }
                for lbl, r in zip(unk_ho_labels, unk_res)
            ],
        }

    return {
        "config": cfg.to_dict(),
        "all_worlds_pass": bool(all_pass),
        "per_world": per_world,
    }


def _build_before_after_comparison(
    *,
    baseline_path: Path,
    primary_ood: Mapping[str, Any],
    gates: Mapping[str, Any],
) -> dict[str, Any]:
    if not baseline_path.exists():
        return {"baseline_available": False, "baseline_path": str(baseline_path)}

    before = json.loads(baseline_path.read_text(encoding="utf-8"))
    before_ood = before.get("two_axis_ood", {})
    before_maze = before_ood.get("per_item", {}).get("maze_regimes", {})
    before_noise_diag = before_ood.get("broken_noise_diagnostics", {})
    after_maze = primary_ood["maze_summary"]
    after_maze_gt = primary_ood["maze_gt_summary"]
    after_noise_diag = primary_ood["broken_noise_diagnostics"]

    per_regime: dict[str, Any] = {}
    for key in sorted(after_maze.keys()):
        b_item = before_maze.get(key, {})
        a_item = after_maze[key]
        a_gt = after_maze_gt[key]
        per_regime[key] = {
            "before_r2a2_atlas_ood_ratio": float(b_item.get("atlas_ood_ratio", 0.0)),
            "before_r2a2_quadrant": b_item.get("quadrant"),
            "before_r2a2_struct_z": float(b_item.get("struct_z_score", 0.0)),
            "after_r2a3_atlas_ood_ratio": float(a_item["atlas_ood_ratio"]),
            "after_r2a3_local_block_ratio": float(a_item["local_block_ood_ratio"]),
            "after_r2a3_geodesic_block_ratio": a_item["geodesic_block_ood_ratio"],
            "after_r2a3_dominant_block": str(a_item["dominant_atlas_block"]),
            "after_r2a3_quadrant": str(a_item["quadrant"]),
            "after_r2a3_struct_z": float(a_item["struct_z_score"]),
            "after_r2a3_gt_reference": {
                "atlas_ood_ratio": float(a_gt["atlas_ood_ratio"]),
                "local_block_ood_ratio": float(a_gt["local_block_ood_ratio"]),
                "geodesic_block_ood_ratio": a_gt["geodesic_block_ood_ratio"],
                "dominant_atlas_block": str(a_gt["dominant_atlas_block"]),
                "quadrant": str(a_gt["quadrant"]),
            },
        }

    return {
        "baseline_available": True,
        "baseline_schema_version": before.get("schema_version"),
        "baseline_created_at": before.get("created_at"),
        "per_regime": per_regime,
        "auroc": {
            "before_r2a2": before_ood.get("auroc", {}),
            "after_r2a3": primary_ood["auroc"],
        },
        "quadrant_counts": {
            "before_r2a2": before_ood.get("quadrant_counts", {}),
            "after_r2a3": primary_ood["quadrant_counts"],
        },
        "broken_noise": {
            "before_r2a2_n_broken_noise": int(
                before_ood.get("quadrant_counts", {})
                .get("broken_noise_rewired", {})
                .get("broken_noise", 0)
            ),
            "before_r2a2_max_struct_z": float(before_noise_diag.get("max_struct_z_score", 0.0)),
            "before_r2a2_max_struct_z_tag": before_noise_diag.get("max_struct_z_tag"),
            "after_r2a3_n_broken_noise": int(
                primary_ood["quadrant_counts"]["broken_noise_rewired"]["broken_noise"]
            ),
            "after_r2a3_max_struct_z": float(after_noise_diag["max_struct_z_score"]),
            "after_r2a3_max_struct_z_tag": after_noise_diag["max_struct_z_tag"],
        },
        "gates": {
            "before_r2a2": before.get("gates", {}),
            "after_r2a3": dict(gates),
        },
    }


def run_experiment(*, quick: bool, output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    ep_canonical = 25 if quick else 180
    ep_vision = 12 if quick else 80
    ep_seq = 20 if quick else 140
    n_perm_sel = 10 if quick else 50
    n_perm_cal = 20 if quick else 100
    n_null_rewires = 10 if quick else 30

    split_sizes = {"train": 524, "probe_train": 180, "eval": 160, "ghost": 160}

    maze_consensus_ghosts: dict[str, GhostGraph] = {}
    maze_gt_ghosts: dict[str, GhostGraph] = {}
    maze_regime_telemetry: dict[str, Any] = {}

    for r_idx, braid in enumerate(MAZE_BRAID_RATIOS):
        regime_key = f"braid_{braid:.2f}"
        t_reg = time.perf_counter()

        params = MazeParams(
            grid_size=MAZE_GRID_SIZE,
            braid_ratio=braid,
            maze_seed=MAZE_SEED,
            n_landmarks=8,
            walk_length=16,
            n_fourier_freqs=6,
        )
        world = MazeWorld(params)
        splits = world.sample_disjoint_splits(split_sizes, seed=100 + r_idx)
        assert_disjoint_anchor_sets(splits)

        train_views = world.render_views(splits["train"])
        eval_views = world.render_views(splits["eval"])
        ghost_views = world.render_views(splits["ghost"])

        train_y = world.render_targets(splits["train"])["landmark_distances"]
        eval_y = world.render_targets(splits["eval"])["landmark_distances"]

        gt_chart = world.ground_truth_chart(splits["ghost"], k=MAZE_K)
        gt_ghost_proxy = _chart_to_ghost_graph(gt_chart, world.world_id)
        maze_gt_ghosts[regime_key] = gt_ghost_proxy

        # Body 1: CanonicalMLPTrunk (symbolic)
        sym_dim = int(train_views["symbolic"].data.shape[1])
        out_dim = int(train_y.shape[1])
        can_model = _build_canonical_maze_model(sym_dim, out_dim, init_seed=1000 + r_idx)
        mu_in, sd_in = compute_standardization_stats(
            np.asarray(train_views["symbolic"].data, dtype=np.float32)
        )
        can_model.input_adapter.set_input_stats(mu_in, sd_in)
        adapter_before = _snapshot_state(can_model.input_adapter)

        _train_canonical_regressor(
            can_model,
            np.asarray(train_views["symbolic"].data, dtype=np.float32),
            np.asarray(train_y, dtype=np.float32),
            seed=1100 + r_idx,
            epochs=ep_canonical,
            batch_size=64,
            lr=3e-3,
            weight_decay=1e-4,
        )
        if not _verify_adapter_frozen(can_model, adapter_before):
            raise RuntimeError(f"Frozen InputAdapter mutated during training in {regime_key}!")
        can_val_reg = compute_regression_metrics(eval_y, _predict_canonical(can_model, eval_views["symbolic"]))
        can_ghost_bundles = _extract_canonical_bundles(
            can_model, "body_canonical_symbolic", ghost_views["symbolic"]
        )
        can_health = check_representation_health(can_ghost_bundles["latent"])

        # Body 2: VisionCNNBody (image)
        vis_body = VisionCNNBody(
            body_id="body_vision_cnn",
            in_channels=5,
            image_size=MAZE_GRID_SIZE,
            output_dim=out_dim,
            init_seed=2000 + r_idx,
        )
        vis_body.fit(
            train_views["image"],
            train_y,
            seed=2100 + r_idx,
            epochs=ep_vision,
            batch_size=64,
            lr=2e-3,
            weight_decay=1e-4,
        )
        vis_val_reg = compute_regression_metrics(eval_y, vis_body.predict(eval_views["image"]))
        vis_ghost_bundles = vis_body.extract_embeddings(ghost_views["image"], vis_body.available_layers)
        vis_health = check_representation_health(vis_ghost_bundles["latent"])

        # Body 3: HistorySeqBody (sequence)
        seq_body = HistorySeqBody(
            body_id="body_history_seq",
            sequence_length=params.walk_length,
            input_features=10,
            output_dim=out_dim,
            init_seed=3000 + r_idx,
        )
        seq_body.fit(
            train_views["sequence"],
            train_y,
            seed=3100 + r_idx,
            epochs=ep_seq,
            batch_size=64,
            lr=3e-3,
            weight_decay=1e-4,
        )
        seq_val_reg = compute_regression_metrics(eval_y, seq_body.predict(eval_views["sequence"]))
        seq_ghost_bundles = seq_body.extract_embeddings(ghost_views["sequence"], seq_body.available_layers)
        seq_health = check_representation_health(seq_ghost_bundles["latent"])

        # Layer Selection & 3-Body Consensus Ghost (min_agreement=0.66)
        body_layer_charts: dict[str, dict[str, LocalChart]] = {
            "body_canonical_symbolic": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in can_ghost_bundles.items()
            },
            "body_vision_cnn": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in vis_ghost_bundles.items()
            },
            "body_history_seq": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in seq_ghost_bundles.items()
            },
        }
        sel_res = select_best_ghost_layers(
            body_layer_charts, n_permutations=n_perm_sel, seed=500 + r_idx
        )
        selected_charts = [
            body_layer_charts[bid][lname] for bid, lname in sel_res.selected_layers.items()
        ]
        cons_res = extract_consensus_ghost(
            world.world_id,
            selected_charts,
            min_agreement=CONSENSUS_MIN_AGREEMENT,
            mutual=False,
            n_permutations=n_perm_cal,
            seed=600 + r_idx,
        )
        if cons_res.ghost is None:
            raise RuntimeError(f"Consensus Ghost extraction produced empty graph for {regime_key}!")
        cons_ghost = cons_res.ghost
        maze_consensus_ghosts[regime_key] = cons_ghost

        cons_chart = _ghost_to_local_chart(cons_ghost, source_id=f"{regime_key}_consensus")
        cons_gt_cal = calibrate_pair(cons_chart, gt_chart, n_permutations=n_perm_cal, seed=650 + r_idx)
        cons_gt_prf = evaluate_ghost_against_ground_truth(cons_ghost, gt_chart)
        cons_fp = compute_ghost_fingerprint(cons_ghost, n_eigenvalues=8)

        maze_regime_telemetry[regime_key] = {
            "elapsed_sec": float(time.perf_counter() - t_reg),
            "val_r2": {
                "canonical_symbolic": float(can_val_reg["r2"]),
                "vision_cnn": float(vis_val_reg["r2"]),
                "history_seq": float(seq_val_reg["r2"]),
            },
            "is_collapsed": {
                "canonical_symbolic": bool(can_health.is_collapsed),
                "vision_cnn": bool(vis_health.is_collapsed),
                "history_seq": bool(seq_health.is_collapsed),
            },
            "consensus_ghost": {
                "n_edges": int(cons_ghost.n_edges),
                "n_cc": int(cons_fp.n_connected_components),
                "largest_component_ratio": float(cons_fp.largest_component_ratio),
                "isolated_node_ratio": float(cons_fp.isolated_node_ratio),
                "gt_maze_cal": float(cons_gt_cal.calibrated_score),
                "gt_maze_f1": float(cons_gt_prf["f1"]),
            },
        }

    # Build 3-World Atlas (18), Known Holdout (6), and Rewired Nulls (18)
    atlas_graphs, atlas_labels, holdout_graphs, holdout_labels = (
        _build_3world_atlas_and_holdout_ghosts(quick=quick)
    )
    maze_keys = list(maze_consensus_ghosts.keys())
    maze_graphs = [maze_consensus_ghosts[k] for k in maze_keys]
    maze_gt_list = [maze_gt_ghosts[k] for k in maze_keys]

    noise_graphs: list[GhostGraph] = []
    noise_tags: list[str] = []
    for idx, k in enumerate(maze_keys):
        noise_graphs.append(
            make_rewired_null_ghost(
                maze_consensus_ghosts[k], seed=8000 + idx, mode="degree_preserving"
            )
        )
        noise_tags.append(f"{k}_rewired_deg")
        noise_graphs.append(
            make_rewired_null_ghost(
                maze_consensus_ghosts[k], seed=8100 + idx, mode="erdos_renyi"
            )
        )
        noise_tags.append(f"{k}_rewired_er")
    for idx, (g, lbl) in enumerate(zip(holdout_graphs, holdout_labels)):
        noise_graphs.append(
            make_rewired_null_ghost(g, seed=8200 + idx, mode="degree_preserving")
        )
        noise_tags.append(f"{lbl}_ho{idx}_rewired_deg")
        noise_graphs.append(
            make_rewired_null_ghost(g, seed=8300 + idx, mode="erdos_renyi")
        )
        noise_tags.append(f"{lbl}_ho{idx}_rewired_er")

    # ---- Section 3: 5 Feature/Aggregation Ablation Variants ----
    variant_configs: dict[str, TwoAxisOODConfig] = {
        "r2a2_local_72d_with_ew": TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            include_edge_weights=True,
            include_geodesic_block=False,
            block_aggregation="concat_rms",
            seed=42,
        ),
        "local_66d_no_ew": TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            include_edge_weights=False,
            include_geodesic_block=False,
            block_aggregation="concat_rms",
            seed=42,
        ),
        "concat_81d_no_ew": TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="concat_rms",
            seed=42,
        ),
        "two_block_max_k3": TwoAxisOODConfig(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=42,
        ),
        "two_block_max_k2": TwoAxisOODConfig(
            k_neighbors=2,
            n_null_rewires=n_null_rewires,
            threshold_mode="cluster_robust",
            include_edge_weights=False,
            include_geodesic_block=True,
            block_aggregation="max_block",
            seed=42,
        ),
    }

    ablation_variants: dict[str, Any] = {}
    primary_two_block_ood: dict[str, Any] = {}
    for vname, vcfg in variant_configs.items():
        is_primary = vname == "two_block_max_k3"
        res = _evaluate_variant(
            cfg=vcfg,
            atlas_graphs=atlas_graphs,
            atlas_labels=atlas_labels,
            holdout_graphs=holdout_graphs,
            holdout_labels=holdout_labels,
            maze_keys=maze_keys,
            maze_graphs=maze_graphs,
            maze_gt_graphs=maze_gt_list,
            noise_graphs=noise_graphs,
            noise_tags=noise_tags,
            include_full_per_item=is_primary,
        )
        if is_primary:
            primary_two_block_ood = res
            ablation_variants[vname] = {k: v for k, v in res.items() if k != "per_item"}
        else:
            ablation_variants[vname] = res

    # ---- Section 2: R-1 3-World Leave-One-World-Out (LOWO) Validation ----
    r1_lowo_validation = {
        "primary_k3": _run_r1_lowo_suite(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            atlas_graphs=atlas_graphs,
            atlas_labels=atlas_labels,
            holdout_graphs=holdout_graphs,
            holdout_labels=holdout_labels,
        ),
        "reference_k2": _run_r1_lowo_suite(
            k_neighbors=2,
            n_null_rewires=n_null_rewires,
            atlas_graphs=atlas_graphs,
            atlas_labels=atlas_labels,
            holdout_graphs=holdout_graphs,
            holdout_labels=holdout_labels,
        ),
    }

    # ---- Pre-registered Gate Evaluation (A3-G1 .. A3-G5) ----
    lowo_k3 = r1_lowo_validation["primary_k3"]
    lowo_per_world_pass = {
        w: bool(lowo_k3["per_world"][w]["pass_a3_g1"]) for w in R1_WORLDS
    }
    if all(lowo_per_world_pass.values()):
        a3_g1_status = "PASS"
    elif any(lowo_per_world_pass.values()):
        a3_g1_status = "PARTIAL"
    else:
        a3_g1_status = "FAIL"

    known_ok_count = primary_two_block_ood["quadrant_counts"]["known_in_atlas_holdout"][
        "known_in_atlas"
    ]
    b00 = primary_two_block_ood["maze_summary"]["braid_0.00"]
    b15 = primary_two_block_ood["maze_summary"]["braid_0.15"]
    b50 = primary_two_block_ood["maze_summary"]["braid_0.50"]
    b00_frontier = bool(
        b00["quadrant"] == "unknown_frontier"
        and b00["atlas_ood_ratio"] > 1.0
        and b00["is_structured"]
    )
    monotonic_transition = bool(b00["atlas_ood_ratio"] > b50["atlas_ood_ratio"])
    ho_6_of_6 = bool(known_ok_count == len(holdout_graphs))
    if ho_6_of_6 and b00_frontier and monotonic_transition:
        a3_g2_status = "PASS"
    elif ho_6_of_6 and (b00_frontier or monotonic_transition):
        a3_g2_status = "PARTIAL"
    else:
        a3_g2_status = "FAIL"

    auroc_a2_maze = primary_two_block_ood["auroc"]["axis2_maze_vs_rewired_null"]
    auroc_a2_all = primary_two_block_ood["auroc"]["axis2_all_structured_vs_rewired_null"]
    bn_count = primary_two_block_ood["quadrant_counts"]["broken_noise_rewired"]["broken_noise"]
    a3_g3_pass = bool(auroc_a2_maze >= 0.95 and auroc_a2_all >= 0.95 and bn_count >= 17)
    a3_g3_status = "PASS" if a3_g3_pass else "FAIL"

    gates: dict[str, Any] = {
        "A3-G1": a3_g1_status,
        "A3-G1_details": {
            "per_world_pass": lowo_per_world_pass,
            "per_world_auroc": {
                w: float(lowo_k3["per_world"][w]["auroc_ood_ratio"]) for w in R1_WORLDS
            },
        },
        "A3-G2": a3_g2_status,
        "A3-G2_details": {
            "known_holdout_6_of_6": ho_6_of_6,
            "braid_0.00_unknown_frontier": b00_frontier,
            "braid_0.00_atlas_ood_ratio": float(b00["atlas_ood_ratio"]),
            "braid_0.15_atlas_ood_ratio": float(b15["atlas_ood_ratio"]),
            "braid_0.50_atlas_ood_ratio": float(b50["atlas_ood_ratio"]),
            "monotonic_braid00_gt_braid50": monotonic_transition,
        },
        "A3-G3": a3_g3_status,
        "A3-G3_details": {
            "axis2_auroc_maze_ge_095": bool(auroc_a2_maze >= 0.95),
            "axis2_auroc_all_ge_095": bool(auroc_a2_all >= 0.95),
            "broken_noise_count": int(bn_count),
            "broken_noise_total": int(len(noise_graphs)),
            "broken_noise_18_of_18_achieved": bool(bn_count == len(noise_graphs)),
            "broken_noise_max_struct_z": float(
                primary_two_block_ood["broken_noise_diagnostics"]["max_struct_z_score"]
            ),
        },
        "A3-G4": "VERIFY_VIA_PYTEST",
        "A3-G5": "VERIFY_VIA_PYTEST_AND_HASHES",
    }

    before_after = _build_before_after_comparison(
        baseline_path=R2A2_BASELINE_PATH,
        primary_ood=primary_two_block_ood,
        gates=gates,
    )

    total_elapsed = float(time.perf_counter() - t_start)

    report: dict[str, Any] = {
        "schema_version": "exp10_r2a3_geodesic_ood_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "total_elapsed_sec": total_elapsed,
        "hyperparams": {
            "grid_size": MAZE_GRID_SIZE,
            "braid_ratios": list(MAZE_BRAID_RATIOS),
            "maze_seed": MAZE_SEED,
            "k": MAZE_K,
            "metric": METRIC,
            "consensus_min_agreement": CONSENSUS_MIN_AGREEMENT,
            "ep_canonical": ep_canonical,
            "ep_vision": ep_vision,
            "ep_seq": ep_seq,
            "n_perm_sel": n_perm_sel,
            "n_perm_cal": n_perm_cal,
            "n_null_rewires": n_null_rewires,
        },
        "gates": gates,
        "maze_regime_telemetry": maze_regime_telemetry,
        "primary_two_block_ood": primary_two_block_ood,
        "r1_lowo_validation": r1_lowo_validation,
        "ablation_variants": ablation_variants,
        "before_after_comparison": before_after,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "r2a3_geodesic_ood_diagnostics.json"
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[exp10_r2a3_geodesic_ood] Saved diagnostics to {out_path} ({total_elapsed:.1f}s)")
    print(
        f"[exp10_r2a3_geodesic_ood] Gates: A3-G1={gates['A3-G1']}, "
        f"A3-G2={gates['A3-G2']}, A3-G3={gates['A3-G3']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Ghost Batch R2-A.3 Global Geodesic Two-Block OOD & LOWO Verification"
    )
    parser.add_argument("--quick", action="store_true", help="Run fast smoke verification")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "exp10_maze_ood",
        help="Output directory for r2a3_geodesic_ood_diagnostics.json",
    )
    args = parser.parse_args()
    run_experiment(quick=bool(args.quick), output_dir=args.output_dir)


if __name__ == "__main__":
    main()
