"""Batch R2-B Main Experiment: 6-Regime Maze Corpus + 3-World 2-Axis OOD Phase Transition + 4-World Absorption & Unified WD.

Demonstrates the four pillars of Milestone R-2:
  1. 6-regime x 2-seed = 12-body Maze corpus (0% anchor overlap, 4-way disjoint splits,
     3 heterogeneous bodies + 3-body Consensus Ghost at min_agreement=0.66, k=10) plus
     2 unseen holdout Mazes (holdout_tree braid=0.02 seed=901, holdout_mid_loop braid=0.22 seed=902).
  2. 2-Axis OOD fault detection & braid_ratio phase-transition curve from the frozen
     3-world Atlas (18 graphs, retaining lorenz_rho26p00) under the pre-registered primary
     TwoAxisOODConfig (k_neighbors=2, include_edge_weights=False, include_geodesic_block=True,
     block_aggregation="max_block") plus k_neighbors=3 sensitivity ablation and R-1 LOWO.
  3. 4-World Atlas absorption (30 graphs = 18 R-1 + 12 Maze) & Fault Closure verification:
     unseen holdout_tree transitions Quadrant II (unknown_frontier) -> Quadrant I
     (known_in_atlas, closest_cluster="maze") while preserving 6/6 Known Holdout and
     >= 95% Broken Noise rejection across 22 Rewired Nulls.
  4. 4-World unified ConditionalWeightDiffusion (48 trunks = 36 read-only R-1 trunks +
     12 Maze trunks, 2-stage Hungarian aligned) with 0-grad 6-condition causal verification
     across all 4 worlds and OFAT cond_ood_decay_scale (ON=1.5 vs OFF=None) bit-invariance.

Usage:
    python experiments/exp10_maze_ood_and_4world.py --quick --output-dir /tmp/exp10_r2b_quick
    python experiments/exp10_maze_ood_and_4world.py --output-dir artifacts/exp10_maze_ood
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
from ghost.core.knn import build_local_chart, chart_to_adjacency_mask
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import (
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    ObservationView,
    assert_disjoint_anchor_sets,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    ConditionalWeightDiffusion,
    GhostConditionConfig,
    OutputHead,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    WeightDiffusionConfig,
    align_canonical_trunk_corpus,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
    evaluate_svd_reconstruction_ceiling,
    load_canonical_trunk_safetensors,
    make_rewired_null_ghost,
    save_canonical_trunk_safetensors,
)
from ghost.worlds.lorenz import LorenzParams, LorenzWorld
from ghost.worlds.maze import MazeParams, MazeWorld
from ghost.worlds.modular import ModularArithWorld
from ghost.worlds.pendulum import PendulumParams, PendulumWorld

_EPS = 1e-12
EXP09_DIR = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd"
EXP09_CORPUS_DIR = EXP09_DIR / "corpus"
EXP09_MANIFEST_PATH = EXP09_CORPUS_DIR / "corpus_manifest.json"

TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
EXPECTED_TRUNK_PARAMS = 14496
EXPECTED_COND_DIM = 75

ADAPTER_SEED_CONTINUOUS_3D = 1001
ADAPTER_SEED_MODULAR = 1002
ADAPTER_SEED_MAZE_SYMBOLIC = 1003

MAZE_GRID_SIZE = 32
MAZE_N_LANDMARKS = 8
MAZE_WALK_LENGTH = 16
MAZE_N_FOURIER = 6
MAZE_K = 10
MAZE_SEEDS: tuple[int, ...] = (42, 142)
MAZE_BRAID_RATIOS_FULL: tuple[float, ...] = (0.00, 0.05, 0.15, 0.30, 0.50, 0.80)
MAZE_BRAID_RATIOS_QUICK: tuple[float, ...] = (0.00, 0.15, 0.80)
MAZE_HOLDOUT_SPECS: tuple[dict[str, Any], ...] = (
    {"key": "holdout_tree", "braid_ratio": 0.02, "maze_seed": 901},
    {"key": "holdout_mid_loop", "braid_ratio": 0.22, "maze_seed": 902},
)
MAZE_SPLIT_SIZES: dict[str, int] = {
    "train": 524,
    "probe_train": 180,
    "eval": 160,
    "ghost": 160,
}

MODULAR_P = 59
MODULAR_TRAIN_FRACTION = 0.5
MODULAR_N_PROBE_TRAIN = 800
MODULAR_N_EVAL = 400
MODULAR_N_GEO = 240
MODULAR_K_GEO = 15
MODULAR_GHOST_N = 240
MODULAR_GHOST_K = 45
MODULAR_LR = 3e-3
MODULAR_BETAS = (0.9, 0.98)
MODULAR_WD = 1.0

CONT_K = 10
CONT_GHOST_N = 160
METRIC = "cosine"
CONSENSUS_MIN_AGREEMENT_3BODY = 0.66
CONSENSUS_MIN_AGREEMENT_2BODY = 0.67

R1_WORLDS: tuple[str, ...] = ("pendulum", "lorenz", "modular")
FOUR_WORLDS: tuple[str, ...] = ("pendulum", "lorenz", "modular", "maze")
SWAPPED_SOURCE_MAP_4W: dict[str, str] = {
    "pendulum": "lorenz",
    "lorenz": "modular",
    "modular": "maze",
    "maze": "lorenz",
}
EVAL_CONDITIONS_ORDER: tuple[str, ...] = (
    "random_init",
    "matched",
    "swapped",
    "rewired_deg",
    "rewired_er",
    "supervised_oracle",
)
WD_CONDITIONS_ORDER: tuple[str, ...] = ("matched", "swapped", "rewired_deg", "rewired_er")


def _to_int64_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(array, dtype=np.int64, copy=True, order="C"))


def _scalar_summary(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "values": []}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Pure-NumPy average rank computation for Spearman correlation."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Pure-NumPy Spearman rank correlation coefficient."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.shape[0] < 2:
        raise ValueError(f"Spearman requires 1D equal-length arrays of len >= 2, got {xa.shape}, {ya.shape}.")
    rx = _rankdata_average(xa)
    ry = _rankdata_average(ya)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= _EPS:
        return 0.0
    return float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))


def _compute_fourier_circle_metrics(
    embeddings: np.ndarray,
    targets: np.ndarray,
    p: int,
) -> dict[str, float]:
    p_val = int(p)
    emb = np.asarray(embeddings, dtype=np.float64)
    tgt_i = np.asarray(targets, dtype=np.int64)
    global_mean = np.mean(emb, axis=0)
    class_means = np.empty((p_val, emb.shape[1]), dtype=np.float64)
    for c in range(p_val):
        mask = tgt_i == c
        class_means[c] = np.mean(emb[mask], axis=0) if bool(np.any(mask)) else global_mean

    fft_vals = np.fft.rfft(class_means, axis=0)[1:]
    if fft_vals.shape[0] == 0:
        return {
            "top5_energy_ratio": 0.0,
            "top1_energy_ratio": 0.0,
            "ipr": 0.0,
            "effective_frequencies": 0.0,
        }
    power = np.sum(np.abs(fft_vals) ** 2, axis=1)
    total_power = float(np.sum(power))
    if not math.isfinite(total_power) or total_power <= _EPS:
        return {
            "top5_energy_ratio": 0.0,
            "top1_energy_ratio": 0.0,
            "ipr": 0.0,
            "effective_frequencies": 0.0,
        }
    q = power / total_power
    q_sorted = np.sort(q)[::-1]
    top1 = float(q_sorted[0])
    top5 = float(np.sum(q_sorted[: min(5, int(q_sorted.shape[0]))]))
    ipr = float(np.sum(q * q))
    eff_freq = float(1.0 / ipr) if ipr > _EPS else 0.0
    return {
        "top5_energy_ratio": float(np.clip(top5, 0.0, 1.0)),
        "top1_energy_ratio": float(np.clip(top1, 0.0, 1.0)),
        "ipr": float(np.clip(ipr, 0.0, 1.0)),
        "effective_frequencies": eff_freq,
    }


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


def _compute_split_overlap_ratio(splits: Mapping[str, AnchorSet]) -> float:
    names = list(splits.keys())
    max_overlap = 0.0
    for i in range(len(names)):
        s_i = set(int(x) for x in splits[names[i]].anchor_ids.tolist())
        for j in range(i + 1, len(names)):
            s_j = set(int(x) for x in splits[names[j]].anchor_ids.tolist())
            denom = max(min(len(s_i), len(s_j)), 1)
            ov = float(len(s_i.intersection(s_j)) / denom)
            if ov > max_overlap:
                max_overlap = ov
    return max_overlap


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


def _chart_jaccard_overlap(c1: LocalChart, c2: LocalChart) -> float:
    m1 = chart_to_adjacency_mask(c1)
    m2 = chart_to_adjacency_mask(c2)
    inter = int(np.count_nonzero(m1 & m2))
    union = int(np.count_nonzero(m1 | m2))
    return float(inter / max(union, 1))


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


def _extract_latent_bundle(
    model: CanonicalTrunkModel,
    body_id: str,
    view: ObservationView,
) -> EmbeddingBundle:
    model.eval()
    with torch.no_grad():
        x_t = to_float32_tensor(np.asarray(view.data, dtype=np.float32))
        _, feats = model.forward_with_features(x_t)
        lat = feats["latent"].detach().cpu().to(dtype=torch.float64).numpy()
    return EmbeddingBundle(
        body_id=body_id,
        layer_name="latent",
        anchor_ids=view.anchor_ids,
        embeddings=lat,
    )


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
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    grad_clip_norm: float = 5.0,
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
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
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
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
            optimizer.step()
        scheduler.step()
    model.eval()


def _fit_regression_output_head_on_frozen_trunk(
    trunk: CanonicalMLPTrunk,
    input_dim: int,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    *,
    ridge_alpha: float = 1e-3,
) -> CanonicalTrunkModel:
    """Wrap a read-only R-1 CanonicalMLPTrunk with its frozen adapter and exact closed-form ridge head."""
    x_np = np.asarray(train_inputs, dtype=np.float32)
    y_np = np.asarray(train_targets, dtype=np.float32)
    in_mean, in_std = compute_standardization_stats(x_np)
    t_mean, t_std = compute_standardization_stats(y_np)

    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=True,
    )
    adapter.set_input_stats(in_mean, in_std)
    adapter.eval()
    trunk_copy = copy.deepcopy(trunk)
    trunk_copy.eval()

    with torch.no_grad():
        x_t = to_float32_tensor(x_np)
        lat = trunk_copy(adapter(x_t)).detach().cpu().to(dtype=torch.float64).numpy()

    y_norm = ((y_np - t_mean[None, :]) / t_std[None, :]).astype(np.float64)
    n, d = lat.shape
    design = np.concatenate([lat, np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * float(ridge_alpha)
    reg[d, d] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y_norm)
    w_mat = coef[:d, :].T.astype(np.float32)
    b_vec = coef[d, :].astype(np.float32)

    head = OutputHead(
        TRUNK_CFG.latent_dim,
        int(y_np.shape[1]),
        task_type="regression",
        use_target_norm=True,
    )
    head.set_target_stats(t_mean, t_std)
    with torch.no_grad():
        head.head.weight.copy_(torch.from_numpy(w_mat))
        if head.head.bias is not None:
            head.head.bias.copy_(torch.from_numpy(b_vec))

    model = CanonicalTrunkModel(adapter, trunk_copy, head)
    model.eval()
    return model


def _fit_classification_output_head_on_frozen_trunk(
    trunk: CanonicalMLPTrunk,
    input_dim: int,
    num_classes: int,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    *,
    seed: int = 42,
    steps: int = 250,
) -> CanonicalTrunkModel:
    """Wrap a read-only R-1 Modular CanonicalMLPTrunk with its frozen adapter and linear classifier head."""
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=False,
    )
    adapter.eval()
    trunk_copy = copy.deepcopy(trunk)
    trunk_copy.eval()

    x_t = to_float32_tensor(np.asarray(train_inputs, dtype=np.float32))
    y_t = _to_int64_tensor(np.asarray(train_targets, dtype=np.int64))
    with torch.no_grad():
        lat_t = trunk_copy(adapter(x_t)).detach()

    seed_everything(seed)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        num_classes,
        task_type="classification",
        use_target_norm=False,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=5e-2, weight_decay=1e-4)
    head.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = head(lat_t)
        loss = F.cross_entropy(logits, y_t)
        loss.backward()
        opt.step()
    head.eval()

    model = CanonicalTrunkModel(adapter, trunk_copy, head)
    model.eval()
    return model


def _train_maze_world_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker training 3 heterogeneous bodies and extracting 3-body Consensus Ghost for one Maze."""
    torch.set_num_threads(int(job.get("num_threads", 2)))
    t0 = time.perf_counter()

    key = str(job["key"])
    braid = float(job["braid_ratio"])
    maze_seed = int(job["maze_seed"])
    split_seed = int(job["split_seed"])
    body_seed_base = int(job["body_seed_base"])
    ep_canonical = int(job["ep_canonical"])
    ep_vision = int(job["ep_vision"])
    ep_seq = int(job["ep_seq"])
    n_perm_sel = int(job["n_perm_sel"])
    n_perm_cal = int(job["n_perm_cal"])
    extract_eval_ref_ghost = bool(job.get("extract_eval_ref_ghost", False))

    params = MazeParams(
        grid_size=MAZE_GRID_SIZE,
        braid_ratio=braid,
        maze_seed=maze_seed,
        n_landmarks=MAZE_N_LANDMARKS,
        walk_length=MAZE_WALK_LENGTH,
        n_fourier_freqs=MAZE_N_FOURIER,
    )
    world = MazeWorld(params)
    splits = world.sample_disjoint_splits(MAZE_SPLIT_SIZES, seed=split_seed)
    assert_disjoint_anchor_sets(splits)
    split_overlap_ratio = _compute_split_overlap_ratio(splits)
    if split_overlap_ratio != 0.0:
        raise RuntimeError(f"Non-zero split overlap ({split_overlap_ratio}) in {key}!")

    train_views = world.render_views(splits["train"])
    eval_views = world.render_views(splits["eval"])
    ghost_views = world.render_views(splits["ghost"])

    train_y = world.render_targets(splits["train"])["landmark_distances"]
    eval_y = world.render_targets(splits["eval"])["landmark_distances"]

    gt_chart = world.ground_truth_chart(splits["ghost"], k=MAZE_K)
    euc_chart = world.euclidean_baseline_chart(splits["ghost"], k=MAZE_K)
    gt_vs_euc_overlap = _chart_jaccard_overlap(gt_chart, euc_chart)
    gt_ghost_proxy = _chart_to_ghost_graph(gt_chart, world.world_id)

    # Raw 3-view baselines on splits["ghost"]
    raw_view_cal: dict[str, float] = {}
    for v_idx, vname in enumerate(("symbolic", "image", "sequence")):
        arr = np.asarray(ghost_views[vname].data, dtype=np.float64)
        flat = arr.reshape(arr.shape[0], -1)
        raw_bundle = EmbeddingBundle(
            body_id=f"raw_{vname}",
            layer_name="raw",
            anchor_ids=splits["ghost"].anchor_ids,
            embeddings=flat,
        )
        raw_chart = build_local_chart(raw_bundle, k=MAZE_K, metric=METRIC)
        cal_raw = calibrate_pair(
            raw_chart, gt_chart, n_permutations=n_perm_cal, seed=body_seed_base + 50 + v_idx
        )
        raw_view_cal[vname] = float(cal_raw.calibrated_score)

    # Body 1: CanonicalMLPTrunk (symbolic)
    sym_dim = int(train_views["symbolic"].data.shape[1])
    out_dim = int(train_y.shape[1])
    can_model = _build_canonical_maze_model(sym_dim, out_dim, init_seed=body_seed_base + 1)
    mu_in, sd_in = compute_standardization_stats(
        np.asarray(train_views["symbolic"].data, dtype=np.float32)
    )
    can_model.input_adapter.set_input_stats(mu_in, sd_in)
    adapter_before = _snapshot_state(can_model.input_adapter)

    _train_canonical_regressor(
        can_model,
        np.asarray(train_views["symbolic"].data, dtype=np.float32),
        np.asarray(train_y, dtype=np.float32),
        seed=body_seed_base + 11,
        epochs=ep_canonical,
        batch_size=64,
        lr=3e-3,
        weight_decay=1e-4,
    )
    adapter_frozen_ok = _verify_adapter_frozen(can_model, adapter_before)
    if not adapter_frozen_ok:
        raise RuntimeError(f"Frozen InputAdapter mutated during training in {key}!")

    can_val_reg = compute_regression_metrics(
        eval_y, _predict_canonical(can_model, eval_views["symbolic"])
    )
    can_ghost_bundles = _extract_canonical_bundles(
        can_model, "body_canonical_symbolic", ghost_views["symbolic"]
    )
    can_health = check_representation_health(can_ghost_bundles["latent"])
    trunk_l2 = float(np.linalg.norm(can_model.pack_trunk_weights().astype(np.float64)))

    # Body 2: VisionCNNBody (image)
    vis_body = VisionCNNBody(
        body_id="body_vision_cnn",
        in_channels=5,
        image_size=MAZE_GRID_SIZE,
        output_dim=out_dim,
        init_seed=body_seed_base + 101,
    )
    vis_body.fit(
        train_views["image"],
        train_y,
        seed=body_seed_base + 111,
        epochs=ep_vision,
        batch_size=64,
        lr=2e-3,
        weight_decay=1e-4,
    )
    vis_val_reg = compute_regression_metrics(eval_y, vis_body.predict(eval_views["image"]))
    vis_ghost_bundles = vis_body.extract_embeddings(
        ghost_views["image"], vis_body.available_layers
    )
    vis_health = check_representation_health(vis_ghost_bundles["latent"])

    # Body 3: HistorySeqBody (sequence)
    seq_body = HistorySeqBody(
        body_id="body_history_seq",
        sequence_length=params.walk_length,
        input_features=10,
        output_dim=out_dim,
        init_seed=body_seed_base + 201,
    )
    seq_body.fit(
        train_views["sequence"],
        train_y,
        seed=body_seed_base + 211,
        epochs=ep_seq,
        batch_size=64,
        lr=3e-3,
        weight_decay=1e-4,
    )
    seq_val_reg = compute_regression_metrics(eval_y, seq_body.predict(eval_views["sequence"]))
    seq_ghost_bundles = seq_body.extract_embeddings(
        ghost_views["sequence"], seq_body.available_layers
    )
    seq_health = check_representation_health(seq_ghost_bundles["latent"])

    # Layer selection & 3-body Consensus Ghost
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
        body_layer_charts, n_permutations=n_perm_sel, seed=body_seed_base + 301
    )
    selected_layers = dict(sel_res.selected_layers)
    selected_charts = [body_layer_charts[bid][lname] for bid, lname in selected_layers.items()]
    cons_res = extract_consensus_ghost(
        world.world_id,
        selected_charts,
        min_agreement=CONSENSUS_MIN_AGREEMENT_3BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=body_seed_base + 401,
    )
    if cons_res.ghost is None:
        raise RuntimeError(f"Consensus Ghost extraction returned None for {key}!")
    cons_ghost = cons_res.ghost

    # Per-body GT metrics on selected layers
    per_body_ghost_metrics: dict[str, Any] = {}
    for b_idx, (bid, lname) in enumerate(selected_layers.items()):
        b_chart = body_layer_charts[bid][lname]
        b_ghost = _chart_to_ghost_graph(b_chart, world.world_id)
        b_cal = calibrate_pair(
            b_chart, gt_chart, n_permutations=n_perm_cal, seed=body_seed_base + 500 + b_idx
        )
        b_prf = evaluate_chart_against_ground_truth(b_chart, gt_chart)
        b_fp = compute_ghost_fingerprint(b_ghost, n_eigenvalues=8)
        per_body_ghost_metrics[bid] = {
            "selected_layer": lname,
            "gt_maze_cal": float(b_cal.calibrated_score),
            "gt_maze_f1": float(b_prf["f1"]),
            "n_cc": int(b_fp.n_connected_components),
            "largest_component_ratio": float(b_fp.largest_component_ratio),
            "isolated_node_ratio": float(b_fp.isolated_node_ratio),
            "n_edges": int(b_ghost.n_edges),
        }

    # Consensus Ghost GT & topology metrics
    cons_chart = _ghost_to_local_chart(cons_ghost, source_id=f"{key}_consensus")
    cons_gt_cal = calibrate_pair(
        cons_chart, gt_chart, n_permutations=n_perm_cal, seed=body_seed_base + 601
    )
    cons_gt_prf = evaluate_ghost_against_ground_truth(cons_ghost, gt_chart)
    cons_fp = compute_ghost_fingerprint(cons_ghost, n_eigenvalues=8)

    # Rewired Null (Deg / ER) baseline against GT
    rew_deg = make_rewired_null_ghost(cons_ghost, seed=body_seed_base + 701, mode="degree_preserving")
    rew_er = make_rewired_null_ghost(cons_ghost, seed=body_seed_base + 702, mode="erdos_renyi")
    rew_deg_cal = calibrate_pair(
        _ghost_to_local_chart(rew_deg, source_id=f"{key}_rew_deg"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=body_seed_base + 711,
    )
    rew_er_cal = calibrate_pair(
        _ghost_to_local_chart(rew_er, source_id=f"{key}_rew_er"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=body_seed_base + 712,
    )

    # Optional eval-split reference Ghost (for 4-world WD evaluation on holdout_tree)
    eval_ref_ghost: GhostGraph | None = None
    if extract_eval_ref_ghost:
        can_eval_b = _extract_canonical_bundles(
            can_model, "body_canonical_symbolic", eval_views["symbolic"]
        )[selected_layers["body_canonical_symbolic"]]
        vis_eval_b = vis_body.extract_embeddings(
            eval_views["image"], [selected_layers["body_vision_cnn"]]
        )[selected_layers["body_vision_cnn"]]
        seq_eval_b = seq_body.extract_embeddings(
            eval_views["sequence"], [selected_layers["body_history_seq"]]
        )[selected_layers["body_history_seq"]]
        ev_charts = [
            build_local_chart(can_eval_b, k=MAZE_K, metric=METRIC),
            build_local_chart(vis_eval_b, k=MAZE_K, metric=METRIC),
            build_local_chart(seq_eval_b, k=MAZE_K, metric=METRIC),
        ]
        ev_cons = extract_consensus_ghost(
            world.world_id,
            ev_charts,
            min_agreement=CONSENSUS_MIN_AGREEMENT_3BODY,
            mutual=False,
            n_permutations=n_perm_cal,
            seed=body_seed_base + 801,
        )
        if ev_cons.ghost is None:
            raise RuntimeError(f"Eval reference Consensus Ghost returned None for {key}!")
        eval_ref_ghost = ev_cons.ghost

    topo = world.topology
    elapsed = float(time.perf_counter() - t0)
    telemetry = {
        "key": key,
        "world_id": world.world_id,
        "braid_ratio": braid,
        "maze_seed": maze_seed,
        "split_seed": split_seed,
        "split_sizes": dict(MAZE_SPLIT_SIZES),
        "split_overlap_ratio": float(split_overlap_ratio),
        "elapsed_sec": elapsed,
        "adapter_frozen_verified": bool(adapter_frozen_ok),
        "trunk_l2": trunk_l2,
        "val_r2": {
            "canonical_symbolic": float(can_val_reg["r2"]),
            "vision_cnn": float(vis_val_reg["r2"]),
            "history_seq": float(seq_val_reg["r2"]),
        },
        "effective_rank": {
            "canonical_symbolic": float(can_health.effective_rank),
            "vision_cnn": float(vis_health.effective_rank),
            "history_seq": float(seq_health.effective_rank),
        },
        "is_collapsed": {
            "canonical_symbolic": bool(can_health.is_collapsed),
            "vision_cnn": bool(vis_health.is_collapsed),
            "history_seq": bool(seq_health.is_collapsed),
        },
        "selected_layers": selected_layers,
        "per_body_ghost_metrics": per_body_ghost_metrics,
        "consensus_ghost": {
            "n_edges": int(cons_ghost.n_edges),
            "n_cc": int(cons_fp.n_connected_components),
            "largest_component_ratio": float(cons_fp.largest_component_ratio),
            "isolated_node_ratio": float(cons_fp.isolated_node_ratio),
            "gt_maze_cal": float(cons_gt_cal.calibrated_score),
            "gt_maze_f1": float(cons_gt_prf["f1"]),
            "calibrated_alignment_score": float(cons_ghost.calibrated_alignment_score),
        },
        "raw_3view_gt_cal": raw_view_cal,
        "rewired_null_gt_cal": {
            "rewired_deg": float(rew_deg_cal.calibrated_score),
            "rewired_er": float(rew_er_cal.calibrated_score),
        },
        "maze_geometry": {
            "betti_1": int(topo.betti_1),
            "diameter": int(topo.diameter),
            "dead_end_ratio": float(topo.dead_end_ratio),
            "mean_detour_ratio": float(topo.mean_detour_ratio),
            "n_undirected_edges": int(topo.n_undirected_edges),
            "gt_vs_euclidean_overlap": float(gt_vs_euc_overlap),
        },
    }

    can_state_np = {k: v.detach().cpu().numpy().copy() for k, v in can_model.state_dict().items()}
    return {
        "key": key,
        "world_id": world.world_id,
        "braid_ratio": braid,
        "maze_seed": maze_seed,
        "split_seed": split_seed,
        "sym_dim": sym_dim,
        "out_dim": out_dim,
        "can_state_np": can_state_np,
        "consensus_ghost": cons_ghost,
        "gt_ghost_proxy": gt_ghost_proxy,
        "eval_ref_ghost": eval_ref_ghost,
        "telemetry": telemetry,
    }


def _reconstruct_canonical_maze_model(
    state_np: Mapping[str, np.ndarray],
    sym_dim: int,
    out_dim: int,
) -> CanonicalTrunkModel:
    adapter = build_frozen_orthogonal_input_adapter(
        sym_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=ADAPTER_SEED_MAZE_SYMBOLIC,
        use_input_norm=True,
    )
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        out_dim,
        task_type="regression",
        use_target_norm=True,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    sd = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in state_np.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _sample_continuous_anchors(
    world: PendulumWorld | LorenzWorld,
    n: int,
    seed: int,
) -> AnchorSet:
    if isinstance(world, PendulumWorld):
        return world.sample_uniform_anchors(n=n, seed=seed)
    return world.sample_anchors(n=n, seed=seed)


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

    # 1. Pendulum (6 params x 2 seeds = 12 trunks) -> 6 Atlas + 2 Holdout
    pend_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["pendulum"]:
        pend_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for p_idx, (length_val, pair) in enumerate(sorted(pend_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = PendulumWorld(params=PendulumParams(length=length_val), world_id=pair[0]["world_id"])
        a_atlas = world.sample_anchors(CONT_GHOST_N, seed=5000 + p_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(
            t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
        )
        c1 = _trunk_latent_chart(
            t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
        )
        cons = extract_consensus_ghost(
            world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
            mutual=False, n_permutations=n_perm, seed=5100 + p_idx,
        )
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Pendulum Atlas ghost for L={length_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("pendulum")

        if p_idx < 2:
            a_ho = world.sample_anchors(CONT_GHOST_N, seed=5500 + p_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(
                t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
            )
            h1 = _trunk_latent_chart(
                t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
            )
            cons_ho = extract_consensus_ghost(
                world.world_id, [h0, h1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
                mutual=False, n_permutations=n_perm, seed=5600 + p_idx,
            )
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Pendulum Holdout ghost for L={length_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("pendulum")

    # 2. Lorenz (6 params x 2 seeds = 12 trunks, INCLUDING lorenz_rho26p00) -> 6 Atlas + 2 Holdout
    lor_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["lorenz"]:
        lor_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for l_idx, (rho_val, pair) in enumerate(sorted(lor_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = LorenzWorld(params=LorenzParams(rho=rho_val), world_id=pair[0]["world_id"])
        a_atlas = world.sample_anchors(CONT_GHOST_N, seed=6000 + l_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(
            t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
        )
        c1 = _trunk_latent_chart(
            t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
        )
        cons = extract_consensus_ghost(
            world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
            mutual=False, n_permutations=n_perm, seed=6100 + l_idx,
        )
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Lorenz Atlas ghost for rho={rho_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("lorenz")

        if l_idx < 2:
            a_ho = world.sample_anchors(CONT_GHOST_N, seed=6500 + l_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(
                t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
            )
            h1 = _trunk_latent_chart(
                t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
            )
            cons_ho = extract_consensus_ghost(
                world.world_id, [h0, h1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
                mutual=False, n_permutations=n_perm, seed=6600 + l_idx,
            )
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Lorenz Holdout ghost for rho={rho_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("lorenz")

    # 3. Modular Z_59 (12 trunks -> 6 pairs) -> 6 Atlas + 2 Holdout
    mod_entries = sorted(entries_by_dom["modular"], key=lambda x: str(x["body_id"]))
    mod_world = ModularArithWorld(p=MODULAR_P, operation="add")
    for m_idx in range(6):
        e0, e1 = mod_entries[2 * m_idx], mod_entries[2 * m_idx + 1]
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e0["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e1["safetensors_file"])
        a_atlas = mod_world.sample_anchors(MODULAR_GHOST_N, seed=7000 + m_idx)
        v_atlas = mod_world.render_views(a_atlas)["onehot"]
        c0 = _trunk_latent_chart(
            t0, v_atlas, input_dim=2 * MODULAR_P, adapter_seed=ADAPTER_SEED_MODULAR,
            use_input_norm=False, k=MODULAR_GHOST_K, body_id=e0["body_id"],
        )
        c1 = _trunk_latent_chart(
            t1, v_atlas, input_dim=2 * MODULAR_P, adapter_seed=ADAPTER_SEED_MODULAR,
            use_input_norm=False, k=MODULAR_GHOST_K, body_id=e1["body_id"],
        )
        cons = extract_consensus_ghost(
            mod_world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
            mutual=False, n_permutations=n_perm, seed=7100 + m_idx,
        )
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Modular Atlas ghost pair {m_idx}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("modular")

        if m_idx < 2:
            a_ho = mod_world.sample_anchors(MODULAR_GHOST_N, seed=7500 + m_idx)
            v_ho = mod_world.render_views(a_ho)["onehot"]
            h0 = _trunk_latent_chart(
                t0, v_ho, input_dim=2 * MODULAR_P, adapter_seed=ADAPTER_SEED_MODULAR,
                use_input_norm=False, k=MODULAR_GHOST_K, body_id=e0["body_id"],
            )
            h1 = _trunk_latent_chart(
                t1, v_ho, input_dim=2 * MODULAR_P, adapter_seed=ADAPTER_SEED_MODULAR,
                use_input_norm=False, k=MODULAR_GHOST_K, body_id=e1["body_id"],
            )
            cons_ho = extract_consensus_ghost(
                mod_world.world_id, [h0, h1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
                mutual=False, n_permutations=n_perm, seed=7600 + m_idx,
            )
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


def _ood_result_compact(r: Any) -> dict[str, Any]:
    return {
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


def _run_r1_lowo_suite(
    *,
    k_neighbors: int,
    n_null_rewires: int,
    atlas_graphs: Sequence[GhostGraph],
    atlas_labels: Sequence[str],
    holdout_graphs: Sequence[GhostGraph],
    holdout_labels: Sequence[str],
) -> dict[str, Any]:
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
            auroc_ratio >= 0.95 and known_ok == len(known_ho) and unk_ok == len(unk_ho)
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
            "pass": world_pass,
            "known_items": [
                {"label": lbl, **_ood_result_compact(r)}
                for lbl, r in zip(known_ho_labels, known_res)
            ],
            "unknown_items": [
                {"label": lbl, **_ood_result_compact(r)}
                for lbl, r in zip(unk_ho_labels, unk_res)
            ],
        }
    return {
        "config": cfg.to_dict(),
        "all_worlds_pass": bool(all_pass),
        "per_world": per_world,
    }


def _evaluate_3world_ood_suite(
    *,
    cfg: TwoAxisOODConfig,
    atlas_graphs: Sequence[GhostGraph],
    atlas_labels: Sequence[str],
    holdout_graphs: Sequence[GhostGraph],
    holdout_labels: Sequence[str],
    maze_corpus_items: Sequence[dict[str, Any]],
    maze_gt_by_braid: Mapping[str, GhostGraph],
    maze_holdout_items: Sequence[dict[str, Any]],
    noise_graphs: Sequence[GhostGraph],
    noise_tags: Sequence[str],
) -> tuple[TwoAxisOODDetector, dict[str, Any]]:
    t0 = time.perf_counter()
    detector = TwoAxisOODDetector(cfg).fit(atlas_graphs, cluster_labels=atlas_labels)

    known_res = detector.score_batch(holdout_graphs, seed_offset=100)
    maze_corpus_res = detector.score_batch(
        [item["consensus_ghost"] for item in maze_corpus_items], seed_offset=2000
    )
    gt_keys = sorted(maze_gt_by_braid.keys())
    maze_gt_res = detector.score_batch([maze_gt_by_braid[k] for k in gt_keys], seed_offset=3500)
    maze_ho_res = detector.score_batch(
        [item["consensus_ghost"] for item in maze_holdout_items], seed_offset=4200
    )
    noise_res = detector.score_batch(noise_graphs, seed_offset=5000)

    auroc_axis1_ratio = TwoAxisOODDetector.compute_auroc(
        [r.atlas_ood_ratio for r in maze_corpus_res],
        [r.atlas_ood_ratio for r in known_res],
    )
    auroc_axis2_maze = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in maze_corpus_res],
        [r.struct_z_score for r in noise_res],
    )
    auroc_axis2_all = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in (known_res + maze_corpus_res + maze_ho_res)],
        [r.struct_z_score for r in noise_res],
    )

    # Phase-transition curve grouped by braid_ratio
    by_braid: dict[float, list[tuple[dict[str, Any], Any]]] = {}
    all_braids: list[float] = []
    all_ratios: list[float] = []
    maze_corpus_summary: dict[str, Any] = {}
    for item, res in zip(maze_corpus_items, maze_corpus_res):
        b = float(item["braid_ratio"])
        by_braid.setdefault(b, []).append((item, res))
        all_braids.append(b)
        all_ratios.append(float(res.atlas_ood_ratio))
        maze_corpus_summary[str(item["key"])] = {
            "braid_ratio": b,
            "maze_seed": int(item["maze_seed"]),
            "betti_1": int(item["telemetry"]["maze_geometry"]["betti_1"]),
            "mean_detour_ratio": float(item["telemetry"]["maze_geometry"]["mean_detour_ratio"]),
            **_ood_result_compact(res),
        }

    phase_curve_by_braid: list[dict[str, Any]] = []
    regime_braids: list[float] = []
    regime_mean_ratios: list[float] = []
    for b in sorted(by_braid.keys()):
        pairs = by_braid[b]
        ratios = [float(r.atlas_ood_ratio) for _, r in pairs]
        local_r = [float(r.local_block_ood_ratio) for _, r in pairs]
        geo_r = [
            float(r.geodesic_block_ood_ratio)
            for _, r in pairs
            if r.geodesic_block_ood_ratio is not None
        ]
        z_scores = [float(r.struct_z_score) for _, r in pairs]
        bettis = [float(it["telemetry"]["maze_geometry"]["betti_1"]) for it, _ in pairs]
        detours = [float(it["telemetry"]["maze_geometry"]["mean_detour_ratio"]) for it, _ in pairs]
        n_frontier = sum(1 for _, r in pairs if r.quadrant == "unknown_frontier")
        regime_braids.append(b)
        regime_mean_ratios.append(float(np.mean(ratios)))
        phase_curve_by_braid.append(
            {
                "braid_ratio": b,
                "regime_key": f"braid_{b:.2f}",
                "n_seeds": len(pairs),
                "n_unknown_frontier": int(n_frontier),
                "mean_atlas_ood_ratio": float(np.mean(ratios)),
                "std_atlas_ood_ratio": float(np.std(ratios, ddof=0)),
                "mean_local_block_ood_ratio": float(np.mean(local_r)),
                "mean_geodesic_block_ood_ratio": float(np.mean(geo_r)) if geo_r else None,
                "mean_struct_z_score": float(np.mean(z_scores)),
                "mean_betti_1": float(np.mean(bettis)),
                "mean_detour_ratio": float(np.mean(detours)),
                "per_seed": [
                    {
                        "key": str(it["key"]),
                        "maze_seed": int(it["maze_seed"]),
                        "atlas_ood_ratio": float(r.atlas_ood_ratio),
                        "local_block_ood_ratio": float(r.local_block_ood_ratio),
                        "geodesic_block_ood_ratio": None
                        if r.geodesic_block_ood_ratio is None
                        else float(r.geodesic_block_ood_ratio),
                        "struct_z_score": float(r.struct_z_score),
                        "quadrant": str(r.quadrant),
                        "closest_cluster": r.closest_cluster,
                    }
                    for it, r in pairs
                ],
            }
        )

    spearman_all_12 = compute_spearman_rho(all_braids, all_ratios)
    spearman_regime_means = compute_spearman_rho(regime_braids, regime_mean_ratios)

    noise_z = [float(r.struct_z_score) for r in noise_res]
    payload: dict[str, Any] = {
        "elapsed_sec": float(time.perf_counter() - t0),
        "config": cfg.to_dict(),
        "atlas_size": int(detector.atlas_size),
        "feature_dim": int(detector.feature_dim),
        "loo_stats": detector.loo_stats,
        "geo_loo_stats": detector.geo_loo_stats,
        "per_cluster_thresholds": {k: float(v) for k, v in detector.per_cluster_thresholds.items()},
        "geo_per_cluster_thresholds": None
        if detector.geo_per_cluster_thresholds is None
        else {k: float(v) for k, v in detector.geo_per_cluster_thresholds.items()},
        "auroc": {
            "axis1_ood_ratio_maze_vs_known_holdout": float(auroc_axis1_ratio),
            "axis2_maze_vs_rewired_null": float(auroc_axis2_maze),
            "axis2_all_structured_vs_rewired_null": float(auroc_axis2_all),
        },
        "quadrant_counts": {
            "known_in_atlas_holdout": _quadrant_counts(known_res),
            "maze_corpus": _quadrant_counts(maze_corpus_res),
            "maze_gt_reference": _quadrant_counts(maze_gt_res),
            "maze_unseen_holdout": _quadrant_counts(maze_ho_res),
            "broken_noise_rewired": _quadrant_counts(noise_res),
        },
        "broken_noise_diagnostics": {
            "max_struct_z_score": float(max(noise_z)),
            "max_struct_z_tag": str(noise_tags[int(np.argmax(noise_z))]),
            "n_broken_noise": int(sum(1 for r in noise_res if r.quadrant == "broken_noise")),
            "n_false_positives": int(sum(1 for r in noise_res if r.is_structured)),
            "n_total": int(len(noise_res)),
        },
        "phase_transition_curve": {
            "spearman_rho_all_corpus": float(spearman_all_12),
            "spearman_rho_regime_means": float(spearman_regime_means),
            "by_braid_ratio": phase_curve_by_braid,
        },
        "known_holdout_summary": [
            {"label": str(lbl), **_ood_result_compact(r)}
            for lbl, r in zip(holdout_labels, known_res)
        ],
        "maze_corpus_summary": maze_corpus_summary,
        "maze_gt_summary": {k: _ood_result_compact(r) for k, r in zip(gt_keys, maze_gt_res)},
        "maze_unseen_holdout_summary": {
            str(it["key"]): {
                "braid_ratio": float(it["braid_ratio"]),
                "maze_seed": int(it["maze_seed"]),
                **_ood_result_compact(r),
            }
            for it, r in zip(maze_holdout_items, maze_ho_res)
        },
        "broken_noise_per_item": [
            {"tag": tag, **_ood_result_compact(r)} for tag, r in zip(noise_tags, noise_res)
        ],
    }
    return detector, payload


def _build_modular_disjoint_splits(world: ModularArithWorld) -> dict[str, Any]:
    m_train_a, m_val_pool = world.sample_split_anchors(MODULAR_TRAIN_FRACTION, seed=42)
    rng_m = np.random.default_rng(4242)
    perm_val = rng_m.permutation(m_val_pool.anchor_ids).astype(np.int64, copy=False)
    m_probe_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[:MODULAR_N_PROBE_TRAIN]),
        metadata={"split": "probe_train"},
    )
    m_eval_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[MODULAR_N_PROBE_TRAIN : MODULAR_N_PROBE_TRAIN + MODULAR_N_EVAL]),
        metadata={"split": "eval"},
    )
    m_ghost_pool_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[MODULAR_N_PROBE_TRAIN + MODULAR_N_EVAL :]),
        metadata={"split": "ghost_pool"},
    )
    assert_disjoint_anchor_sets(
        {
            "train": m_train_a,
            "probe_train": m_probe_a,
            "eval": m_eval_a,
            "ghost_pool": m_ghost_pool_a,
        }
    )
    rng_geo = np.random.default_rng(4243)
    geo_ids = np.sort(rng_geo.choice(m_eval_a.anchor_ids, size=MODULAR_N_GEO, replace=False)).astype(
        np.int64
    )
    geo_a = AnchorSet(world_id=world.world_id, anchor_ids=geo_ids, metadata={"split": "holdout_geo"})
    return {
        "train_a": m_train_a,
        "probe_a": m_probe_a,
        "eval_a": m_eval_a,
        "ghost_pool_a": m_ghost_pool_a,
        "geo_a": geo_a,
        "train_v": world.render_views(m_train_a)["onehot"],
        "train_y": world.targets_for_anchors(m_train_a),
        "probe_v": world.render_views(m_probe_a)["onehot"],
        "probe_y": world.targets_for_anchors(m_probe_a),
        "eval_v": world.render_views(m_eval_a)["onehot"],
        "eval_y": world.targets_for_anchors(m_eval_a),
        "geo_v": world.render_views(geo_a)["onehot"],
        "geo_y": world.targets_for_anchors(geo_a),
        "geo_gt_s1": world.ground_truth_chart(geo_a, k=MODULAR_K_GEO),
        "geo_gt_t2": world.torus_ground_truth_chart(geo_a, k=MODULAR_K_GEO),
    }


def _train_continuous_canonical_model(
    *,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[CanonicalTrunkModel, bool]:
    in_mean, in_std = compute_standardization_stats(train_inputs)
    adapter = build_frozen_orthogonal_input_adapter(
        int(train_inputs.shape[1]),
        TRUNK_CFG.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=True,
    )
    adapter.set_input_stats(in_mean, in_std)
    before_sd = _snapshot_state(adapter)

    seed_everything(seed)
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        int(train_targets.shape[1]),
        task_type="regression",
        use_target_norm=True,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    _train_canonical_regressor(
        model,
        train_inputs,
        train_targets,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
    )
    frozen_ok = _verify_adapter_frozen(model, before_sd)
    return model, frozen_ok


def _train_modular_oracle_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker training one Modular Z_59 CanonicalTrunkModel oracle."""
    torch.set_num_threads(int(job.get("num_threads", 2)))
    seed = int(job["seed"])
    steps = int(job["steps"])
    train_x = np.asarray(job["train_x"], dtype=np.float32)
    train_y = np.asarray(job["train_y"], dtype=np.int64)

    adapter = build_frozen_orthogonal_input_adapter(
        int(train_x.shape[1]),
        TRUNK_CFG.trunk_in_dim,
        seed=ADAPTER_SEED_MODULAR,
        use_input_norm=False,
    )
    before_sd = _snapshot_state(adapter)
    seed_everything(seed)
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        MODULAR_P,
        task_type="classification",
        use_target_norm=False,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    params = list(model.trunk.parameters()) + list(model.output_head.parameters())
    opt = torch.optim.AdamW(params, lr=MODULAR_LR, betas=MODULAR_BETAS, weight_decay=MODULAR_WD)
    x_t = to_float32_tensor(train_x)
    y_t = _to_int64_tensor(train_y)

    model.train()
    model.input_adapter.eval()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x_t)
        loss = F.cross_entropy(logits, y_t)
        loss.backward()
        opt.step()
    model.eval()

    frozen_ok = _verify_adapter_frozen(model, before_sd)
    state_np = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    return {
        "seed": seed,
        "adapter_frozen_verified": bool(frozen_ok),
        "trunk_l2": float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64))),
        "state_np": state_np,
    }


def _reconstruct_modular_model(state_np: Mapping[str, np.ndarray], input_dim: int) -> CanonicalTrunkModel:
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=ADAPTER_SEED_MODULAR,
        use_input_norm=False,
    )
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        MODULAR_P,
        task_type="classification",
        use_target_norm=False,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    sd = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in state_np.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _clone_model_with_trunk_weights(
    template_model: CanonicalTrunkModel,
    flat_trunk_weights: np.ndarray,
) -> CanonicalTrunkModel:
    adapter_copy = copy.deepcopy(template_model.input_adapter)
    trunk_copy = CanonicalMLPTrunk(template_model.trunk.config)
    head_copy = copy.deepcopy(template_model.output_head)
    cloned = CanonicalTrunkModel(adapter_copy, trunk_copy, head_copy)
    cloned.unpack_trunk_weights(flat_trunk_weights)
    cloned.eval()
    return cloned


def _build_random_init_model(
    template_model: CanonicalTrunkModel,
    seed: int,
) -> CanonicalTrunkModel:
    adapter_copy = copy.deepcopy(template_model.input_adapter)
    seed_everything(seed)
    trunk_rand = CanonicalMLPTrunk(template_model.trunk.config)
    head_copy = copy.deepcopy(template_model.output_head)
    rand_m = CanonicalTrunkModel(adapter_copy, trunk_rand, head_copy)
    rand_m.eval()
    return rand_m


def _evaluate_regression_model(
    model: CanonicalTrunkModel,
    body_id: str,
    probe_view: ObservationView,
    probe_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    eval_gt_chart: LocalChart,
    *,
    ref_ghost_chart: LocalChart | None,
    k: int,
    n_perm_eval: int,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        preds = (
            model(to_float32_tensor(np.asarray(eval_view.data, dtype=np.float32)))
            .detach()
            .cpu()
            .to(dtype=torch.float64)
            .numpy()
        )
    if not bool(np.all(np.isfinite(preds))):
        return {
            "finite": False,
            "holdout_r2": None,
            "holdout_mse": None,
            "frozen_probe_r2": None,
            "frozen_probe_mse": None,
            "ref_ghost_calibrated_alignment": None,
            "gt_cal": None,
            "gt_f1": None,
            "representation_health": None,
        }

    reg = compute_regression_metrics(eval_targets, preds)
    try:
        p_emb = _extract_latent_bundle(model, body_id, probe_view)
        e_emb = _extract_latent_bundle(model, body_id, eval_view)
        health = check_representation_health(e_emb)
        probe = evaluate_frozen_linear_probe(
            p_emb, probe_targets, e_emb, eval_targets, ridge_alpha=1e-2
        )
    except ValueError as exc:
        return {
            "finite": False,
            "error": str(exc),
            "holdout_r2": None,
            "holdout_mse": None,
            "frozen_probe_r2": None,
            "frozen_probe_mse": None,
            "ref_ghost_calibrated_alignment": None,
            "gt_cal": None,
            "gt_f1": None,
            "representation_health": None,
        }

    ref_ghost_cal_val: float | None = None
    try:
        chart = build_local_chart(e_emb, k=k, metric=METRIC)
        gt_cal = calibrate_pair(
            chart, eval_gt_chart, n_permutations=n_perm_eval, seed=seed, mode="jaccard"
        )
        gt_prf = evaluate_chart_against_ground_truth(chart, eval_gt_chart)
        gt_cal_val = float(gt_cal.calibrated_score)
        gt_f1_val = float(gt_prf["f1"])
        if ref_ghost_chart is not None:
            rg_cal = calibrate_pair(
                chart, ref_ghost_chart, n_permutations=n_perm_eval, seed=seed + 3, mode="jaccard"
            )
            ref_ghost_cal_val = float(rg_cal.calibrated_score)
    except ValueError:
        gt_cal_val = 0.0
        gt_f1_val = 0.0
        ref_ghost_cal_val = 0.0 if ref_ghost_chart is not None else None

    return {
        "finite": True,
        "holdout_r2": float(reg["r2"]),
        "holdout_mse": float(reg["mse"]),
        "frozen_probe_r2": float(probe.r2),
        "frozen_probe_mse": float(probe.mse),
        "ref_ghost_calibrated_alignment": ref_ghost_cal_val,
        "gt_cal": gt_cal_val,
        "gt_f1": gt_f1_val,
        "representation_health": health.to_dict(),
    }


def _evaluate_modular_model(
    model: CanonicalTrunkModel,
    body_id: str,
    probe_view: ObservationView,
    probe_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    geo_view: ObservationView,
    geo_targets: np.ndarray,
    geo_gt_s1: LocalChart,
    geo_gt_t2: LocalChart,
    *,
    ref_ghost_chart: LocalChart | None,
    n_perm_geo: int,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(to_float32_tensor(np.asarray(eval_view.data, dtype=np.float32)))
        eval_y_t = _to_int64_tensor(eval_targets)
        val_loss = float(F.cross_entropy(logits, eval_y_t).item())
        preds = torch.argmax(logits, dim=-1)
        val_acc = float((preds == eval_y_t).to(dtype=torch.float64).mean().item())
    if not (math.isfinite(val_acc) and math.isfinite(val_loss)):
        return {
            "finite": False,
            "val_acc": None,
            "val_loss": None,
            "frozen_probe_accuracy": None,
            "ref_ghost_calibrated_alignment": None,
            "gt_s1_cal": None,
            "gt_s1_f1": None,
            "gt_t2_cal": None,
            "fourier": None,
            "representation_health": None,
        }

    try:
        p_emb = _extract_latent_bundle(model, body_id, probe_view)
        e_emb = _extract_latent_bundle(model, body_id, eval_view)
        g_emb = _extract_latent_bundle(model, body_id, geo_view)
        probe = evaluate_frozen_classification_probe(
            p_emb, probe_targets, e_emb, eval_targets, num_classes=MODULAR_P, ridge_alpha=1e-2
        )
        health = check_representation_health(g_emb)
    except ValueError as exc:
        return {
            "finite": False,
            "error": str(exc),
            "val_acc": None,
            "val_loss": None,
            "frozen_probe_accuracy": None,
            "ref_ghost_calibrated_alignment": None,
            "gt_s1_cal": None,
            "gt_s1_f1": None,
            "gt_t2_cal": None,
            "fourier": None,
            "representation_health": None,
        }

    fourier = _compute_fourier_circle_metrics(g_emb.embeddings, geo_targets, MODULAR_P)
    ref_ghost_cal_val: float | None = None
    try:
        g_chart = build_local_chart(g_emb, k=MODULAR_K_GEO, metric=METRIC)
        cal_s1 = calibrate_pair(
            g_chart, geo_gt_s1, n_permutations=n_perm_geo, seed=seed, mode="jaccard"
        )
        cal_t2 = calibrate_pair(
            g_chart, geo_gt_t2, n_permutations=n_perm_geo, seed=seed + 1, mode="jaccard"
        )
        gt_prf = evaluate_chart_against_ground_truth(g_chart, geo_gt_s1)
        gt_s1_cal_val = float(cal_s1.calibrated_score)
        gt_s1_f1_val = float(gt_prf["f1"])
        gt_t2_cal_val = float(cal_t2.calibrated_score)
    except ValueError:
        gt_s1_cal_val = 0.0
        gt_s1_f1_val = 0.0
        gt_t2_cal_val = 0.0

    if ref_ghost_chart is not None:
        try:
            g_chart_ref = build_local_chart(g_emb, k=MODULAR_GHOST_K, metric=METRIC)
            rg_cal = calibrate_pair(
                g_chart_ref, ref_ghost_chart, n_permutations=n_perm_geo, seed=seed + 3, mode="jaccard"
            )
            ref_ghost_cal_val = float(rg_cal.calibrated_score)
        except ValueError:
            ref_ghost_cal_val = 0.0

    return {
        "finite": True,
        "val_acc": val_acc,
        "val_loss": val_loss,
        "frozen_probe_accuracy": float(probe.accuracy),
        "frozen_probe_train_accuracy": float(probe.train_accuracy),
        "ref_ghost_calibrated_alignment": ref_ghost_cal_val,
        "gt_s1_cal": gt_s1_cal_val,
        "gt_s1_f1": gt_s1_f1_val,
        "gt_t2_cal": gt_t2_cal_val,
        "fourier": fourier,
        "representation_health": health.to_dict(),
    }


def _primary_probe_key(world_name: str) -> str:
    return "frozen_probe_accuracy" if world_name == "modular" else "frozen_probe_r2"


def _primary_gt_key(world_name: str) -> str:
    if world_name == "modular":
        return "gt_s1_cal"
    if world_name == "maze":
        return "gt_maze_cal"
    return "gt_cal"


def _metric_mean(group: Mapping[str, Any], key: str) -> float | None:
    entry = group.get(key)
    if isinstance(entry, Mapping) and "mean" in entry:
        val = float(entry["mean"])
        return val if math.isfinite(val) else None
    return None


def _summarize_eval_group(
    world_name: str,
    runs: Sequence[dict[str, Any]],
    *,
    ood_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ok_runs = [r for r in runs if r["isfinite"]]
    health_ok = [
        r["eval"]["representation_health"]
        for r in ok_runs
        if r["eval"]["representation_health"] is not None
    ]
    out: dict[str, Any] = {
        "n_seeds": len(runs),
        "n_ok": len(ok_runs),
        "n_non_finite": len(runs) - len(ok_runs),
        "trunk_l2": _scalar_summary([float(r["trunk_l2"]) for r in ok_runs]) if ok_runs else None,
        "any_collapsed": any(bool(h["is_collapsed"]) for h in health_ok) if health_ok else None,
        "effective_rank": (
            _scalar_summary([float(h["effective_rank"]) for h in health_ok]) if health_ok else None
        ),
        "ood_diagnostics": ood_diagnostics,
        "per_seed": list(runs),
    }
    fin_eval = [r["eval"] for r in ok_runs if r["eval"]["finite"]]
    rg_vals = [
        float(e["ref_ghost_calibrated_alignment"])
        for e in fin_eval
        if e.get("ref_ghost_calibrated_alignment") is not None
    ]
    out["ref_ghost_calibrated_alignment"] = _scalar_summary(rg_vals) if rg_vals else None
    if world_name == "modular":
        out["frozen_probe_accuracy"] = (
            _scalar_summary([float(e["frozen_probe_accuracy"]) for e in fin_eval]) if fin_eval else None
        )
        out["val_acc"] = _scalar_summary([float(e["val_acc"]) for e in fin_eval]) if fin_eval else None
        out["gt_s1_cal"] = _scalar_summary([float(e["gt_s1_cal"]) for e in fin_eval]) if fin_eval else None
        out["fourier_top5"] = (
            _scalar_summary([float(e["fourier"]["top5_energy_ratio"]) for e in fin_eval])
            if fin_eval
            else None
        )
    else:
        out["frozen_probe_r2"] = (
            _scalar_summary([float(e["frozen_probe_r2"]) for e in fin_eval]) if fin_eval else None
        )
        out["holdout_r2"] = (
            _scalar_summary([float(e["holdout_r2"]) for e in fin_eval]) if fin_eval else None
        )
        gt_key = "gt_maze_cal" if world_name == "maze" else "gt_cal"
        out[gt_key] = _scalar_summary([float(e["gt_cal"]) for e in fin_eval]) if fin_eval else None
    return out


def _evaluate_4world_wd(
    *,
    diffusion: ConditionalWeightDiffusion,
    conditions_to_eval: Sequence[str],
    sample_seeds: Sequence[int],
    test_ghosts: Mapping[str, GhostGraph],
    rewired_deg_ghosts: Mapping[str, GhostGraph],
    rewired_er_ghosts: Mapping[str, GhostGraph],
    templates_by_world: Mapping[str, CanonicalTrunkModel],
    eval_ctx: Mapping[str, Any],
    n_perm_eval: int,
    random_init_runs_by_world: Mapping[str, list[dict[str, Any]]] | None = None,
    oracle_runs_by_world: Mapping[str, list[dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, str, int], np.ndarray]]:
    causal_out: dict[str, Any] = {}
    sampled_weights_map: dict[tuple[str, str, int], np.ndarray] = {}

    for wname in FOUR_WORLDS:
        swap_w = SWAPPED_SOURCE_MAP_4W[wname]
        tmpl = templates_by_world[wname]
        cond_ghost_map = {
            "matched": test_ghosts[wname],
            "swapped": test_ghosts[swap_w],
            "rewired_deg": rewired_deg_ghosts[wname],
            "rewired_er": rewired_er_ghosts[wname],
        }
        w_res: dict[str, Any] = {
            "swapped_source_world": swap_w,
            "conditions": {},
        }
        if "random_init" in conditions_to_eval and random_init_runs_by_world is not None:
            w_res["conditions"]["random_init"] = _summarize_eval_group(
                wname, random_init_runs_by_world[wname], ood_diagnostics=None
            )

        for cname in WD_CONDITIONS_ORDER:
            if cname not in conditions_to_eval:
                continue
            c_ghost = cond_ghost_map[cname]
            ood_diag = diffusion.compute_condition_ood_diagnostics(c_ghost)
            runs: list[dict[str, Any]] = []
            for s_val in sample_seeds:
                try:
                    gen_w = diffusion.sample_weights(c_ghost, seed=91000 + int(s_val))
                except ValueError as exc:
                    runs.append(
                        {
                            "sample_seed": int(s_val),
                            "isfinite": False,
                            "error": str(exc),
                            "ood_diagnostics": ood_diag,
                            "eval": {"finite": False, "representation_health": None},
                        }
                    )
                    continue

                sampled_weights_map[(wname, cname, int(s_val))] = gen_w.astype(np.float64, copy=True)
                wn = float(np.linalg.norm(gen_w.astype(np.float64)))
                recon_m = _clone_model_with_trunk_weights(tmpl, gen_w)
                ctx = eval_ctx[wname]
                if wname == "modular":
                    ev = _evaluate_modular_model(
                        recon_m,
                        f"wd4_{wname}_{cname}_s{s_val}",
                        ctx["probe_v"],
                        ctx["probe_y"],
                        ctx["eval_v"],
                        ctx["eval_y"],
                        ctx["geo_v"],
                        ctx["geo_y"],
                        ctx["geo_gt_s1"],
                        ctx["geo_gt_t2"],
                        ref_ghost_chart=ctx["ref_ghost_chart"],
                        n_perm_geo=n_perm_eval,
                        seed=76000 + int(s_val) * 19,
                    )
                else:
                    seed_off = {"pendulum": 74000, "lorenz": 75000, "maze": 77000}[wname]
                    ev = _evaluate_regression_model(
                        recon_m,
                        f"wd4_{wname}_{cname}_s{s_val}",
                        ctx["probe_v"],
                        ctx["probe_y"],
                        ctx["eval_v"],
                        ctx["eval_y"],
                        ctx["eval_gt"],
                        ref_ghost_chart=ctx["ref_ghost_chart"],
                        k=CONT_K,
                        n_perm_eval=n_perm_eval,
                        seed=seed_off + int(s_val) * 19,
                    )
                runs.append(
                    {
                        "sample_seed": int(s_val),
                        "isfinite": bool(ev["finite"]),
                        "ood_diagnostics": ood_diag,
                        "trunk_l2": wn,
                        "eval": ev,
                    }
                )
            w_res["conditions"][cname] = _summarize_eval_group(
                wname, runs, ood_diagnostics=ood_diag
            )

        if "supervised_oracle" in conditions_to_eval and oracle_runs_by_world is not None:
            w_res["conditions"]["supervised_oracle"] = _summarize_eval_group(
                wname, oracle_runs_by_world[wname], ood_diagnostics=None
            )
        causal_out[wname] = w_res
    return causal_out, sampled_weights_map


def _compute_svd_variance_ratios(matrix: np.ndarray, dims: Sequence[int]) -> dict[str, Any]:
    x = np.asarray(matrix, dtype=np.float64)
    centered = x - np.mean(x, axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    energy = svals ** 2
    total = float(np.sum(energy))
    cum = np.cumsum(energy) / max(total, _EPS)
    out: dict[str, Any] = {
        "pc1_ratio": float(energy[0] / max(total, _EPS)) if energy.size >= 1 else 0.0,
        "pc2_ratio": float(energy[1] / max(total, _EPS)) if energy.size >= 2 else 0.0,
        "cumulative_2d": float(cum[min(1, cum.size - 1)]) if cum.size >= 1 else 0.0,
        "by_dim": {},
    }
    for d in dims:
        idx = min(int(d), int(cum.size)) - 1
        out["by_dim"][str(d)] = float(cum[idx]) if idx >= 0 else 0.0
    return out


def _load_r1_corpus_and_ghosts(
    *,
    quick: bool,
    m_world: ModularArithWorld,
    m_split: Mapping[str, Any],
    n_perm_ghost: int,
) -> dict[str, Any]:
    """Read-only load of R-1 aligned trunks from artifacts/exp09_unified_3world_wd/corpus/ + 2-body Ghosts."""
    manifest = json.loads(EXP09_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries_by_dom: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["entries"]:
        entries_by_dom.setdefault(str(entry["domain"]), []).append(entry)

    p_keep = (0.6, 1.0, 2.0) if quick else (0.6, 0.8, 1.0, 1.2, 1.8, 2.0)
    l_keep = (26.0, 30.0, 38.0) if quick else (26.0, 28.0, 30.0, 34.0, 36.0, 38.0)
    m_keep_count = 6 if quick else 12

    models_by_dom: dict[str, list[CanonicalTrunkModel]] = {"pendulum": [], "lorenz": [], "modular": []}
    ids_by_dom: dict[str, list[str]] = {"pendulum": [], "lorenz": [], "modular": []}
    meta_by_dom: dict[str, list[dict[str, Any]]] = {"pendulum": [], "lorenz": [], "modular": []}
    ghosts_by_dom: dict[str, list[GhostGraph]] = {"pendulum": [], "lorenz": [], "modular": []}
    cont_splits_by_key: dict[tuple[str, float], dict[str, Any]] = {}

    # 1. Pendulum
    pend_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["pendulum"]:
        pend_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for p_idx, lv in enumerate(p_keep):
        pair = sorted(pend_by_param[lv], key=lambda x: str(x["body_id"]))
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = PendulumWorld(params=PendulumParams(length=lv), world_id=pair[0]["world_id"])
        tr_a = _sample_continuous_anchors(world, 400 if quick else 700, 110000 + p_idx * 100 + 1)
        pr_a = _sample_continuous_anchors(world, 120 if quick else 160, 110000 + p_idx * 100 + 2)
        ev_a = _sample_continuous_anchors(world, 120 if quick else 160, 110000 + p_idx * 100 + 3)
        tr_v = world.render_views(tr_a)["numeric"]
        tr_y = world.render_targets(tr_a, horizon_steps=1)["next_state"]
        cont_splits_by_key[("pendulum", lv)] = {
            "probe_v": world.render_views(pr_a)["numeric"],
            "probe_y": world.render_targets(pr_a, horizon_steps=1)["next_state"],
            "eval_v": world.render_views(ev_a)["numeric"],
            "eval_y": world.render_targets(ev_a, horizon_steps=1)["next_state"],
            "eval_gt": world.ground_truth_chart(ev_a, k=CONT_K),
        }
        for s_idx, (entry, trunk) in enumerate(((pair[0], t0), (pair[1], t1))):
            m = _fit_regression_output_head_on_frozen_trunk(
                trunk, 3, ADAPTER_SEED_CONTINUOUS_3D,
                np.asarray(tr_v.data, dtype=np.float32), tr_y,
            )
            models_by_dom["pendulum"].append(m)
            ids_by_dom["pendulum"].append(str(entry["body_id"]))
            meta_by_dom["pendulum"].append(
                {
                    "world_id": str(entry["world_id"]),
                    "parameter_name": "length",
                    "parameter_value": float(lv),
                    "seed": int(entry["seed"]),
                    "source": "exp09_read_only",
                }
            )
            a_g = world.sample_anchors(CONT_GHOST_N, seed=51000 + p_idx * 10 + s_idx)
            v_g = world.render_views(a_g)["numeric"]
            c0 = _trunk_latent_chart(
                t0, v_g, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
            )
            c1 = _trunk_latent_chart(
                t1, v_g, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
            )
            cons = extract_consensus_ghost(
                world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
                mutual=False, n_permutations=n_perm_ghost, seed=51500 + p_idx * 10 + s_idx,
            )
            if cons.ghost is None:
                raise RuntimeError(f"Failed to extract Pendulum WD corpus ghost for L={lv}, s={s_idx}")
            ghosts_by_dom["pendulum"].append(cons.ghost)

    # 2. Lorenz
    lor_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["lorenz"]:
        lor_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for l_idx, rv in enumerate(l_keep):
        pair = sorted(lor_by_param[rv], key=lambda x: str(x["body_id"]))
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = LorenzWorld(params=LorenzParams(rho=rv), world_id=pair[0]["world_id"])
        tr_a = _sample_continuous_anchors(world, 400 if quick else 700, 210000 + l_idx * 100 + 1)
        pr_a = _sample_continuous_anchors(world, 120 if quick else 160, 210000 + l_idx * 100 + 2)
        ev_a = _sample_continuous_anchors(world, 120 if quick else 160, 210000 + l_idx * 100 + 3)
        tr_v = world.render_views(tr_a)["numeric"]
        tr_y = world.render_targets(tr_a, horizon_steps=5)["next_state"]
        cont_splits_by_key[("lorenz", rv)] = {
            "probe_v": world.render_views(pr_a)["numeric"],
            "probe_y": world.render_targets(pr_a, horizon_steps=5)["next_state"],
            "eval_v": world.render_views(ev_a)["numeric"],
            "eval_y": world.render_targets(ev_a, horizon_steps=5)["next_state"],
            "eval_gt": world.ground_truth_chart(ev_a, k=CONT_K),
        }
        for s_idx, (entry, trunk) in enumerate(((pair[0], t0), (pair[1], t1))):
            m = _fit_regression_output_head_on_frozen_trunk(
                trunk, 3, ADAPTER_SEED_CONTINUOUS_3D,
                np.asarray(tr_v.data, dtype=np.float32), tr_y,
            )
            models_by_dom["lorenz"].append(m)
            ids_by_dom["lorenz"].append(str(entry["body_id"]))
            meta_by_dom["lorenz"].append(
                {
                    "world_id": str(entry["world_id"]),
                    "parameter_name": "rho",
                    "parameter_value": float(rv),
                    "seed": int(entry["seed"]),
                    "source": "exp09_read_only",
                }
            )
            a_g = world.sample_anchors(CONT_GHOST_N, seed=61000 + l_idx * 10 + s_idx)
            v_g = world.render_views(a_g)["numeric"]
            c0 = _trunk_latent_chart(
                t0, v_g, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[0]["body_id"],
            )
            c1 = _trunk_latent_chart(
                t1, v_g, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                use_input_norm=True, k=CONT_K, body_id=pair[1]["body_id"],
            )
            cons = extract_consensus_ghost(
                world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
                mutual=False, n_permutations=n_perm_ghost, seed=61500 + l_idx * 10 + s_idx,
            )
            if cons.ghost is None:
                raise RuntimeError(f"Failed to extract Lorenz WD corpus ghost for rho={rv}, s={s_idx}")
            ghosts_by_dom["lorenz"].append(cons.ghost)

    # 3. Modular Z_59
    mod_entries = sorted(entries_by_dom["modular"], key=lambda x: str(x["body_id"]))[:m_keep_count]
    mod_trunks: list[CanonicalMLPTrunk] = []
    for entry in mod_entries:
        tr, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / entry["safetensors_file"])
        mod_trunks.append(tr)
    m_in_dim = int(m_split["train_v"].data.shape[1])
    for idx, (entry, trunk) in enumerate(zip(mod_entries, mod_trunks)):
        m = _fit_classification_output_head_on_frozen_trunk(
            trunk, m_in_dim, MODULAR_P, ADAPTER_SEED_MODULAR,
            np.asarray(m_split["train_v"].data, dtype=np.float32),
            np.asarray(m_split["train_y"], dtype=np.int64),
            seed=71000 + idx,
            steps=120 if quick else 250,
        )
        models_by_dom["modular"].append(m)
        ids_by_dom["modular"].append(str(entry["body_id"]))
        meta_by_dom["modular"].append(
            {
                "world_id": str(entry["world_id"]),
                "parameter_name": "seed",
                "parameter_value": int(entry["seed"]),
                "seed": int(entry["seed"]),
                "source": "exp09_read_only",
            }
        )
        partner_idx = idx + 1 if idx % 2 == 0 else idx - 1
        a_g = m_world.subsample_anchors(m_split["ghost_pool_a"], n=MODULAR_GHOST_N, seed=72000 + idx)
        v_g = m_world.render_views(a_g)["onehot"]
        c0 = _trunk_latent_chart(
            trunk, v_g, input_dim=m_in_dim, adapter_seed=ADAPTER_SEED_MODULAR,
            use_input_norm=False, k=MODULAR_GHOST_K, body_id=entry["body_id"],
        )
        c1 = _trunk_latent_chart(
            mod_trunks[partner_idx], v_g, input_dim=m_in_dim, adapter_seed=ADAPTER_SEED_MODULAR,
            use_input_norm=False, k=MODULAR_GHOST_K, body_id=mod_entries[partner_idx]["body_id"],
        )
        cons = extract_consensus_ghost(
            m_world.world_id, [c0, c1], min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
            mutual=False, n_permutations=n_perm_ghost, seed=72500 + idx,
        )
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Modular WD corpus ghost for idx={idx}")
        ghosts_by_dom["modular"].append(cons.ghost)

    return {
        "models_by_dom": models_by_dom,
        "ids_by_dom": ids_by_dom,
        "meta_by_dom": meta_by_dom,
        "ghosts_by_dom": ghosts_by_dom,
        "cont_splits_by_key": cont_splits_by_key,
    }


def run_experiment(*, quick: bool, output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_4w_dir = output_dir / "corpus_4world"
    corpus_4w_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    braid_ratios = MAZE_BRAID_RATIOS_QUICK if quick else MAZE_BRAID_RATIOS_FULL
    ep_canonical = 25 if quick else 180
    ep_vision = 12 if quick else 80
    ep_seq = 20 if quick else 140
    n_perm_sel = 10 if quick else 50
    n_perm_cal = 20 if quick else 80
    n_null_rewires = 6 if quick else 30
    cont_oracle_epochs = 30 if quick else 85
    modular_oracle_steps = 1200 if quick else 15000
    n_oracle_seeds = 2 if quick else 2
    sample_seeds: tuple[int, ...] = (0, 1) if quick else (0, 1, 2, 3, 4)
    svd_dims: tuple[int, ...] = (4, 8, 12, 16) if quick else (8, 16, 24, 32)
    wd_latent_dim = 12 if quick else 24
    wd_diffusion_steps = 25 if quick else 40
    wd_epochs = 250 if quick else 1000
    wd_batch_size = 12 if quick else 16
    max_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    n_threads_worker = max(1, min(2, (os.cpu_count() or 2) // max(max_workers, 1)))

    trunk_param_count = int(sum(p.numel() for p in CanonicalMLPTrunk(TRUNK_CFG).parameters()))
    if trunk_param_count != EXPECTED_TRUNK_PARAMS:
        raise RuntimeError(
            f"Unexpected CanonicalMLPTrunk param count {trunk_param_count} != {EXPECTED_TRUNK_PARAMS}."
        )

    # ------------------------------------------------------------------
    # [1/6] Train Maze 6-Regime x 2-Seed Corpus (12) + 2 Unseen Holdouts
    # ------------------------------------------------------------------
    print(
        f"=== exp10_maze_ood_and_4world ({'quick' if quick else 'full'}) | "
        f"{len(braid_ratios)}x{len(MAZE_SEEDS)} Maze corpus + 2 holdouts | workers={max_workers} ===",
        flush=True,
    )
    maze_jobs: list[dict[str, Any]] = []
    for r_idx, braid in enumerate(braid_ratios):
        for s_idx, m_seed in enumerate(MAZE_SEEDS):
            key = f"maze_b{braid:.2f}_s{m_seed}".replace(".", "p")
            maze_jobs.append(
                {
                    "role": "corpus",
                    "key": key,
                    "braid_ratio": float(braid),
                    "maze_seed": int(m_seed),
                    "split_seed": 100 + r_idx * 10 + s_idx,
                    "body_seed_base": 10000 + r_idx * 1000 + s_idx * 300,
                    "ep_canonical": ep_canonical,
                    "ep_vision": ep_vision,
                    "ep_seq": ep_seq,
                    "n_perm_sel": n_perm_sel,
                    "n_perm_cal": n_perm_cal,
                    "extract_eval_ref_ghost": False,
                    "num_threads": n_threads_worker,
                }
            )
    for h_idx, hspec in enumerate(MAZE_HOLDOUT_SPECS):
        maze_jobs.append(
            {
                "role": "holdout",
                "key": str(hspec["key"]),
                "braid_ratio": float(hspec["braid_ratio"]),
                "maze_seed": int(hspec["maze_seed"]),
                "split_seed": 900 + h_idx,
                "body_seed_base": 90000 + h_idx * 1000,
                "ep_canonical": ep_canonical,
                "ep_vision": ep_vision,
                "ep_seq": ep_seq,
                "n_perm_sel": n_perm_sel,
                "n_perm_cal": n_perm_cal,
                "extract_eval_ref_ghost": bool(hspec["key"] == "holdout_tree"),
                "num_threads": n_threads_worker,
            }
        )

    maze_corpus_items: list[dict[str, Any]] = []
    maze_holdout_items: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_train_maze_world_worker, maze_jobs))
    for job, res in zip(maze_jobs, results):
        tel = res["telemetry"]
        print(
            f"  [{job['role']:7s}] {res['key']:20s}: braid={res['braid_ratio']:.2f}, "
            f"seed={res['maze_seed']}, betti1={tel['maze_geometry']['betti_1']:3d}, "
            f"val_r2=({tel['val_r2']['canonical_symbolic']:.3f}/"
            f"{tel['val_r2']['vision_cnn']:.3f}/{tel['val_r2']['history_seq']:.3f}), "
            f"gt_cal={tel['consensus_ghost']['gt_maze_cal']:.3f}, "
            f"n_cc={tel['consensus_ghost']['n_cc']}, t={tel['elapsed_sec']:.1f}s",
            flush=True,
        )
        if job["role"] == "corpus":
            maze_corpus_items.append(res)
        else:
            maze_holdout_items.append(res)

    maze_gt_by_braid: dict[str, GhostGraph] = {}
    for item in maze_corpus_items:
        rkey = f"braid_{float(item['braid_ratio']):.2f}"
        if rkey not in maze_gt_by_braid:
            maze_gt_by_braid[rkey] = item["gt_ghost_proxy"]

    # Verify 0% overlap between unseen holdout Mazes and corpus Mazes
    corpus_world_ids = {str(it["world_id"]) for it in maze_corpus_items}
    holdout_world_ids = {str(it["world_id"]) for it in maze_holdout_items}
    holdout_vs_corpus_world_overlap = float(
        len(corpus_world_ids.intersection(holdout_world_ids)) / max(len(holdout_world_ids), 1)
    )
    if holdout_vs_corpus_world_overlap != 0.0:
        raise RuntimeError(
            f"Unseen holdout Maze world_id collided with corpus: {holdout_vs_corpus_world_overlap}"
        )

    # ------------------------------------------------------------------
    # [2/6] 3-World Atlas (18) + R-1 LOWO + 2-Axis OOD Phase Transition Curve
    # ------------------------------------------------------------------
    print("[2/6] Running R-1 LOWO & 3-World Atlas 2-Axis OOD phase-transition curve...", flush=True)
    atlas_3w_graphs, atlas_3w_labels, holdout_3w_graphs, holdout_3w_labels = (
        _build_3world_atlas_and_holdout_ghosts(quick=quick)
    )

    # 18 Rewired Nulls: 12 from 3-world Known Holdout (Deg+ER) + 6 from 3 representative Maze regimes (Deg+ER)
    rep_braids_for_null = (0.00, 0.15, 0.80) if quick else (0.00, 0.15, 0.50)
    rep_maze_items = [
        next(
            it
            for it in maze_corpus_items
            if abs(float(it["braid_ratio"]) - b) < 1e-9 and int(it["maze_seed"]) == MAZE_SEEDS[0]
        )
        for b in rep_braids_for_null
    ]
    noise_18_graphs: list[GhostGraph] = []
    noise_18_tags: list[str] = []
    for idx, it in enumerate(rep_maze_items):
        noise_18_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8000 + idx, mode="degree_preserving")
        )
        noise_18_tags.append(f"{it['key']}_rewired_deg")
        noise_18_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8100 + idx, mode="erdos_renyi")
        )
        noise_18_tags.append(f"{it['key']}_rewired_er")
    for idx, (g, lbl) in enumerate(zip(holdout_3w_graphs, holdout_3w_labels)):
        noise_18_graphs.append(
            make_rewired_null_ghost(g, seed=8200 + idx, mode="degree_preserving")
        )
        noise_18_tags.append(f"{lbl}_ho{idx}_rewired_deg")
        noise_18_graphs.append(
            make_rewired_null_ghost(g, seed=8300 + idx, mode="erdos_renyi")
        )
        noise_18_tags.append(f"{lbl}_ho{idx}_rewired_er")

    r1_lowo_validation = {
        "primary_k2": _run_r1_lowo_suite(
            k_neighbors=2,
            n_null_rewires=n_null_rewires,
            atlas_graphs=atlas_3w_graphs,
            atlas_labels=atlas_3w_labels,
            holdout_graphs=holdout_3w_graphs,
            holdout_labels=holdout_3w_labels,
        ),
        "sensitivity_k3": _run_r1_lowo_suite(
            k_neighbors=3,
            n_null_rewires=n_null_rewires,
            atlas_graphs=atlas_3w_graphs,
            atlas_labels=atlas_3w_labels,
            holdout_graphs=holdout_3w_graphs,
            holdout_labels=holdout_3w_labels,
        ),
    }

    primary_ood_cfg = TwoAxisOODConfig(
        k_neighbors=2,
        n_null_rewires=n_null_rewires,
        threshold_mode="cluster_robust",
        include_edge_weights=False,
        include_geodesic_block=True,
        block_aggregation="max_block",
        seed=42,
    )
    sens_k3_ood_cfg = TwoAxisOODConfig(
        k_neighbors=3,
        n_null_rewires=n_null_rewires,
        threshold_mode="cluster_robust",
        include_edge_weights=False,
        include_geodesic_block=True,
        block_aggregation="max_block",
        seed=42,
    )

    det_3world, three_world_ood_primary = _evaluate_3world_ood_suite(
        cfg=primary_ood_cfg,
        atlas_graphs=atlas_3w_graphs,
        atlas_labels=atlas_3w_labels,
        holdout_graphs=holdout_3w_graphs,
        holdout_labels=holdout_3w_labels,
        maze_corpus_items=maze_corpus_items,
        maze_gt_by_braid=maze_gt_by_braid,
        maze_holdout_items=maze_holdout_items,
        noise_graphs=noise_18_graphs,
        noise_tags=noise_18_tags,
    )
    _, three_world_ood_k3 = _evaluate_3world_ood_suite(
        cfg=sens_k3_ood_cfg,
        atlas_graphs=atlas_3w_graphs,
        atlas_labels=atlas_3w_labels,
        holdout_graphs=holdout_3w_graphs,
        holdout_labels=holdout_3w_labels,
        maze_corpus_items=maze_corpus_items,
        maze_gt_by_braid=maze_gt_by_braid,
        maze_holdout_items=maze_holdout_items,
        noise_graphs=noise_18_graphs,
        noise_tags=noise_18_tags,
    )

    ood_3w_path = output_dir / "ood_detector_3world.json"
    ood_3w_path.write_text(det_3world.to_json() + "\n", encoding="utf-8")
    det_3world_reloaded = TwoAxisOODDetector.from_json(ood_3w_path.read_text(encoding="utf-8"))
    probe_g = maze_holdout_items[0]["consensus_ghost"]
    r3_orig = det_3world.score(probe_g, seed=9999)
    r3_rel = det_3world_reloaded.score(probe_g, seed=9999)
    ood_3w_rt_diff = float(
        max(
            abs(r3_orig.atlas_ood_ratio - r3_rel.atlas_ood_ratio),
            abs(r3_orig.struct_z_score - r3_rel.struct_z_score),
        )
    )
    three_world_ood_primary["detector_json_path"] = str(ood_3w_path)
    three_world_ood_primary["detector_json_roundtrip_max_abs_diff"] = ood_3w_rt_diff
    three_world_ood_primary["sensitivity_k3"] = three_world_ood_k3

    print(
        f"  3-World OOD (k=2): Spearman(all)={three_world_ood_primary['phase_transition_curve']['spearman_rho_all_corpus']:.3f}, "
        f"KnownHO={three_world_ood_primary['quadrant_counts']['known_in_atlas_holdout']['known_in_atlas']}/6, "
        f"BrokenNoise={three_world_ood_primary['broken_noise_diagnostics']['n_broken_noise']}/18",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [3/6] 4-World Atlas Absorption (30 graphs) & Fault Closure
    # ------------------------------------------------------------------
    print("[3/6] Fitting 4-World Atlas & evaluating Fault Closure...", flush=True)
    atlas_4w_graphs = [*atlas_3w_graphs, *[it["consensus_ghost"] for it in maze_corpus_items]]
    atlas_4w_labels = [*atlas_3w_labels, *(["maze"] * len(maze_corpus_items))]
    det_4world = TwoAxisOODDetector(primary_ood_cfg).fit(
        atlas_4w_graphs, cluster_labels=atlas_4w_labels
    )

    ood_4w_path = output_dir / "ood_detector_4world.json"
    ood_4w_path.write_text(det_4world.to_json() + "\n", encoding="utf-8")
    det_4world_reloaded = TwoAxisOODDetector.from_json(ood_4w_path.read_text(encoding="utf-8"))
    r4_orig = det_4world.score(probe_g, seed=9999)
    r4_rel = det_4world_reloaded.score(probe_g, seed=9999)
    ood_4w_rt_diff = float(
        max(
            abs(r4_orig.atlas_ood_ratio - r4_rel.atlas_ood_ratio),
            abs(r4_orig.struct_z_score - r4_rel.struct_z_score),
        )
    )

    # 22 Rewired Nulls: 18 existing + 4 from 2 unseen holdout Mazes (Deg + ER)
    noise_22_graphs = list(noise_18_graphs)
    noise_22_tags = list(noise_18_tags)
    for h_idx, it in enumerate(maze_holdout_items):
        noise_22_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8400 + h_idx, mode="degree_preserving")
        )
        noise_22_tags.append(f"{it['key']}_rewired_deg")
        noise_22_graphs.append(
            make_rewired_null_ghost(it["consensus_ghost"], seed=8500 + h_idx, mode="erdos_renyi")
        )
        noise_22_tags.append(f"{it['key']}_rewired_er")

    ho_maze_after = det_4world.score_batch(
        [it["consensus_ghost"] for it in maze_holdout_items], seed_offset=4200
    )
    known_3w_after = det_4world.score_batch(holdout_3w_graphs, seed_offset=100)
    noise_22_after = det_4world.score_batch(noise_22_graphs, seed_offset=5000)

    fault_closure_transitions: dict[str, Any] = {}
    for it, after_r in zip(maze_holdout_items, ho_maze_after):
        hkey = str(it["key"])
        before_d = three_world_ood_primary["maze_unseen_holdout_summary"][hkey]
        after_d = _ood_result_compact(after_r)
        fault_closure_transitions[hkey] = {
            "braid_ratio": float(it["braid_ratio"]),
            "maze_seed": int(it["maze_seed"]),
            "before_3world": before_d,
            "after_4world": after_d,
            "closed_to_maze_known": bool(
                before_d["quadrant"] == "unknown_frontier"
                and after_d["quadrant"] == "known_in_atlas"
                and after_d["closest_cluster"] == "maze"
            ),
        }

    n_bn_after = int(sum(1 for r in noise_22_after if r.quadrant == "broken_noise"))
    bn_rejection_rate_after = float(n_bn_after / max(len(noise_22_after), 1))
    n_known_3w_after = int(sum(1 for r in known_3w_after if r.quadrant == "known_in_atlas"))
    four_world_fault_closure: dict[str, Any] = {
        "atlas_size": int(det_4world.atlas_size),
        "cluster_counts": {
            lbl: int(sum(1 for x in atlas_4w_labels if x == lbl)) for lbl in FOUR_WORLDS
        },
        "detector_json_path": str(ood_4w_path),
        "detector_json_roundtrip_max_abs_diff": ood_4w_rt_diff,
        "per_cluster_thresholds": {k: float(v) for k, v in det_4world.per_cluster_thresholds.items()},
        "geo_per_cluster_thresholds": None
        if det_4world.geo_per_cluster_thresholds is None
        else {k: float(v) for k, v in det_4world.geo_per_cluster_thresholds.items()},
        "unseen_maze_transitions": fault_closure_transitions,
        "known_3world_holdout_after": {
            "n_known_in_atlas": n_known_3w_after,
            "n_total": len(known_3w_after),
            "quadrant_counts": _quadrant_counts(known_3w_after),
            "items": [
                {"label": lbl, **_ood_result_compact(r)}
                for lbl, r in zip(holdout_3w_labels, known_3w_after)
            ],
        },
        "broken_noise_22_after": {
            "n_broken_noise": n_bn_after,
            "n_total": len(noise_22_after),
            "rejection_rate": bn_rejection_rate_after,
            "quadrant_counts": _quadrant_counts(noise_22_after),
            "max_struct_z_score": float(max(r.struct_z_score for r in noise_22_after)),
        },
    }
    ht_tr = fault_closure_transitions["holdout_tree"]
    print(
        f"  Fault Closure [holdout_tree]: {ht_tr['before_3world']['quadrant']} "
        f"(ratio={ht_tr['before_3world']['atlas_ood_ratio']:.3f}) -> "
        f"{ht_tr['after_4world']['quadrant']} (ratio={ht_tr['after_4world']['atlas_ood_ratio']:.3f}, "
        f"cluster={ht_tr['after_4world']['closest_cluster']}) | "
        f"Known3W={n_known_3w_after}/6, BN22={n_bn_after}/22 ({bn_rejection_rate_after:.1%})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [4/6] 48-Trunk 4-World Alignment, safetensors Roundtrip & SVD Ceiling
    # ------------------------------------------------------------------
    print("[4/6] Loading read-only R-1 trunks + aligning 4-world corpus...", flush=True)
    m_world = ModularArithWorld(p=MODULAR_P, operation="add")
    m_split = _build_modular_disjoint_splits(m_world)
    r1_bundle = _load_r1_corpus_and_ghosts(
        quick=quick, m_world=m_world, m_split=m_split, n_perm_ghost=n_perm_cal
    )

    maze_models: list[CanonicalTrunkModel] = []
    maze_ids: list[str] = []
    maze_metas: list[dict[str, Any]] = []
    maze_ghosts: list[GhostGraph] = []
    for it in maze_corpus_items:
        m = _reconstruct_canonical_maze_model(it["can_state_np"], it["sym_dim"], it["out_dim"])
        maze_models.append(m)
        maze_ids.append(str(it["key"]))
        maze_metas.append(
            {
                "world_id": str(it["world_id"]),
                "parameter_name": "braid_ratio",
                "parameter_value": float(it["braid_ratio"]),
                "seed": int(it["maze_seed"]),
                "source": "exp10_maze_corpus",
            }
        )
        maze_ghosts.append(it["consensus_ghost"])

    models_by_domain: dict[str, list[CanonicalTrunkModel]] = {
        "pendulum": r1_bundle["models_by_dom"]["pendulum"],
        "lorenz": r1_bundle["models_by_dom"]["lorenz"],
        "modular": r1_bundle["models_by_dom"]["modular"],
        "maze": maze_models,
    }
    ids_by_domain: dict[str, list[str]] = {
        "pendulum": r1_bundle["ids_by_dom"]["pendulum"],
        "lorenz": r1_bundle["ids_by_dom"]["lorenz"],
        "modular": r1_bundle["ids_by_dom"]["modular"],
        "maze": maze_ids,
    }
    meta_by_domain: dict[str, list[dict[str, Any]]] = {
        "pendulum": r1_bundle["meta_by_dom"]["pendulum"],
        "lorenz": r1_bundle["meta_by_dom"]["lorenz"],
        "modular": r1_bundle["meta_by_dom"]["modular"],
        "maze": maze_metas,
    }
    ghosts_by_domain: dict[str, list[GhostGraph]] = {
        "pendulum": r1_bundle["ghosts_by_dom"]["pendulum"],
        "lorenz": r1_bundle["ghosts_by_dom"]["lorenz"],
        "modular": r1_bundle["ghosts_by_dom"]["modular"],
        "maze": maze_ghosts,
    }

    align_report = align_canonical_trunk_corpus(
        models_by_domain,
        anchor_domain="pendulum",
        max_iters=15,
        probe_seed=9100,
        model_ids_by_domain=ids_by_domain,
    )
    align_dict = align_report.to_dict()

    ordered_entries: list[tuple[str, str, CanonicalTrunkModel, dict[str, Any], GhostGraph]] = []
    for dname in FOUR_WORLDS:
        for bid, mod, mmeta, g_obj in zip(
            ids_by_domain[dname],
            models_by_domain[dname],
            meta_by_domain[dname],
            ghosts_by_domain[dname],
        ):
            ordered_entries.append((dname, bid, mod, mmeta, g_obj))

    aligned_weights = np.stack(
        [entry[2].pack_trunk_weights() for entry in ordered_entries], axis=0
    ).astype(np.float32)
    corpus_ghosts_4w = [entry[4] for entry in ordered_entries]
    corpus_l2s = np.linalg.norm(aligned_weights.astype(np.float64), axis=1)

    per_domain_l2: dict[str, Any] = {}
    cursor = 0
    for dname in FOUR_WORLDS:
        cnt = len(models_by_domain[dname])
        per_domain_l2[dname] = _scalar_summary(corpus_l2s[cursor : cursor + cnt].tolist())
        cursor += cnt
    per_domain_l2["all"] = _scalar_summary(corpus_l2s.tolist())

    # Save 48 aligned trunks to corpus_4world/*.safetensors and verify roundtrip max_abs_diff == 0.0
    manifest_entries: list[dict[str, Any]] = []
    corpus_sf_max_abs_diff = 0.0
    for row_idx, (dname, bid, mod, mmeta, _) in enumerate(ordered_entries):
        sf_name = f"{bid}.safetensors"
        sf_path = corpus_4w_dir / sf_name
        save_canonical_trunk_safetensors(
            sf_path,
            mod.trunk,
            metadata={
                "body_id": bid,
                "domain": dname,
                "world_id": mmeta["world_id"],
                "parameter_name": mmeta["parameter_name"],
                "parameter_value": mmeta["parameter_value"],
                "seed": mmeta["seed"],
                "aligned_anchor_domain": "pendulum",
            },
        )
        reloaded_trunk, _ = load_canonical_trunk_safetensors(sf_path)
        w_orig = mod.pack_trunk_weights()
        w_rel = np.concatenate(
            [p.detach().cpu().numpy().ravel() for p in reloaded_trunk.parameters()]
        ).astype(np.float32)
        diff = float(np.max(np.abs(w_orig - w_rel)))
        if diff > corpus_sf_max_abs_diff:
            corpus_sf_max_abs_diff = diff
        manifest_entries.append(
            {
                "row_index": row_idx,
                "body_id": bid,
                "domain": dname,
                "world_id": mmeta["world_id"],
                "parameter_name": mmeta["parameter_name"],
                "parameter_value": mmeta["parameter_value"],
                "seed": mmeta["seed"],
                "source": mmeta["source"],
                "safetensors_file": sf_name,
                "aligned_trunk_l2": float(corpus_l2s[row_idx]),
            }
        )

    manifest_4w_path = corpus_4w_dir / "corpus_manifest_4world.json"
    manifest_4w_payload = {
        "schema_version": "exp10_corpus_manifest_4world_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "anchor_domain": "pendulum",
        "trunk_config": TRUNK_CFG.to_dict(),
        "trunk_param_count": trunk_param_count,
        "n_total_models": len(manifest_entries),
        "max_forward_discrepancy": float(align_report.max_forward_discrepancy),
        "safetensors_roundtrip_max_abs_diff": float(corpus_sf_max_abs_diff),
        "entries": manifest_entries,
    }
    manifest_4w_path.write_text(
        json.dumps(manifest_4w_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    svd_raw = evaluate_svd_reconstruction_ceiling(aligned_weights, svd_dims)
    svd_variance_ratios = _compute_svd_variance_ratios(aligned_weights, (*svd_dims, wd_latent_dim))
    svd_ceiling_summary: dict[str, Any] = {
        "svd_variance_ratios": svd_variance_ratios,
        "by_latent_dim": {
            str(d): {
                "requested_latent_dim": int(svd_raw[d]["requested_latent_dim"]),
                "effective_latent_dim": int(svd_raw[d]["effective_latent_dim"]),
                "explained_variance_ratio": float(svd_raw[d]["explained_variance_ratio"]),
                "mean_rel_l2_error": float(svd_raw[d]["mean_rel_l2_error"]),
                "max_rel_l2_error": float(svd_raw[d]["max_rel_l2_error"]),
                "per_domain_mean_rel_l2_error": {},
            }
            for d in svd_dims
        },
    }
    for d in svd_dims:
        rec_w = np.asarray(svd_raw[d]["reconstructed_weights"], dtype=np.float64)
        orig_w = aligned_weights.astype(np.float64)
        rel_errs = np.linalg.norm(rec_w - orig_w, axis=1) / np.maximum(
            np.linalg.norm(orig_w, axis=1), _EPS
        )
        c_idx = 0
        for dname in FOUR_WORLDS:
            cnt = len(models_by_domain[dname])
            svd_ceiling_summary["by_latent_dim"][str(d)]["per_domain_mean_rel_l2_error"][dname] = (
                float(np.mean(rel_errs[c_idx : c_idx + cnt]))
            )
            c_idx += cnt

    print(
        f"  Aligned {len(ordered_entries)} trunks: max_fwd_diff={align_report.max_forward_discrepancy:.3e}, "
        f"sf_rt_diff={corpus_sf_max_abs_diff:.3e}, "
        f"L2(P/L/M/Maze)=({per_domain_l2['pendulum']['mean']:.1f}/"
        f"{per_domain_l2['lorenz']['mean']:.1f}/{per_domain_l2['modular']['mean']:.1f}/"
        f"{per_domain_l2['maze']['mean']:.1f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [5/6] Fit 4-World ConditionalWeightDiffusion (Main ON + OFAT OFF)
    # ------------------------------------------------------------------
    print(
        f"[5/6] Fitting 4-World ConditionalWeightDiffusion (N={len(ordered_entries)}, "
        f"d={wd_latent_dim}, epochs={wd_epochs})...",
        flush=True,
    )
    cond_cfg = GhostConditionConfig()
    main_wd_cfg = WeightDiffusionConfig(
        latent_dim=wd_latent_dim,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=wd_diffusion_steps,
        epochs=wd_epochs,
        batch_size=wd_batch_size,
        lr=2e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        grad_clip_norm=5.0,
        seed=90001,
        condition_config=cond_cfg,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.5,
    )
    ofat_wd_cfg = WeightDiffusionConfig(
        latent_dim=wd_latent_dim,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=wd_diffusion_steps,
        epochs=wd_epochs,
        batch_size=wd_batch_size,
        lr=2e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        grad_clip_norm=5.0,
        seed=90001,
        condition_config=cond_cfg,
        cond_z_clip=10.0,
        use_cond_layernorm=True,
        cond_ood_decay_scale=None,
        cond_ood_decay_threshold=2.5,
    )

    diffusion_main = ConditionalWeightDiffusion(main_wd_cfg)
    t0_wd = time.perf_counter()
    main_train_res = diffusion_main.fit(aligned_weights, corpus_ghosts_4w)
    main_wd_elapsed = float(time.perf_counter() - t0_wd)
    if diffusion_main._conditioner.feature_dim != EXPECTED_COND_DIM:
        raise RuntimeError(
            f"Expected conditioner feature_dim={EXPECTED_COND_DIM}, "
            f"got {diffusion_main._conditioner.feature_dim}."
        )

    wd_ckpt_path = output_dir / "weight_diffusion_4world.safetensors"
    diffusion_main.save(wd_ckpt_path)
    reloaded_main = ConditionalWeightDiffusion.load(wd_ckpt_path)

    diffusion_ofat_off = ConditionalWeightDiffusion(ofat_wd_cfg)
    t0_off = time.perf_counter()
    ofat_train_res = diffusion_ofat_off.fit(aligned_weights, corpus_ghosts_4w)
    ofat_wd_elapsed = float(time.perf_counter() - t0_off)

    # ------------------------------------------------------------------
    # [6/6] Build 4-World Unseen Test Targets, Oracles & 0-grad Causal Eval
    # ------------------------------------------------------------------
    print("[6/6] Evaluating 4-World 0-grad causal generation & OFAT cond_ood_decay...", flush=True)
    # 1) Pendulum unseen test target (L=1.5, identical to exp09)
    p_test_w = PendulumWorld(params=PendulumParams(length=1.5), world_id="pendulum_L1p50")
    p_tr_a = _sample_continuous_anchors(p_test_w, 600 if quick else 900, 119001)
    p_pr_a = _sample_continuous_anchors(p_test_w, 140 if quick else 180, 119002)
    p_ev_a = _sample_continuous_anchors(p_test_w, 160 if quick else 180, 119003)
    p_gh_a = p_test_w.sample_anchors(CONT_GHOST_N, seed=119004)
    p_tr_v = p_test_w.render_views(p_tr_a)["numeric"]
    p_tr_y = p_test_w.render_targets(p_tr_a, horizon_steps=1)["next_state"]
    p_pr_v = p_test_w.render_views(p_pr_a)["numeric"]
    p_pr_y = p_test_w.render_targets(p_pr_a, horizon_steps=1)["next_state"]
    p_ev_v = p_test_w.render_views(p_ev_a)["numeric"]
    p_ev_y = p_test_w.render_targets(p_ev_a, horizon_steps=1)["next_state"]
    p_ev_gt = p_test_w.ground_truth_chart(p_ev_a, k=CONT_K)

    p_oracles: list[CanonicalTrunkModel] = []
    for o_idx in range(n_oracle_seeds):
        om, ok = _train_continuous_canonical_model(
            adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(p_tr_v.data, dtype=np.float32),
            train_targets=p_tr_y,
            seed=19000 + o_idx,
            epochs=cont_oracle_epochs,
        )
        if not ok:
            raise RuntimeError(f"Pendulum oracle {o_idx} adapter mutated!")
        p_oracles.append(om)
    p_gh_v = p_test_w.render_views(p_gh_a)["numeric"]
    p_test_cons = extract_consensus_ghost(
        p_test_w.world_id,
        [
            build_local_chart(_extract_latent_bundle(p_oracles[0], "p_o0", p_gh_v), k=CONT_K, metric=METRIC),
            build_local_chart(_extract_latent_bundle(p_oracles[1], "p_o1", p_gh_v), k=CONT_K, metric=METRIC),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=119100,
    )
    p_ref_cons = extract_consensus_ghost(
        p_test_w.world_id,
        [
            build_local_chart(_extract_latent_bundle(p_oracles[0], "p_o0", p_ev_v), k=CONT_K, metric=METRIC),
            build_local_chart(_extract_latent_bundle(p_oracles[1], "p_o1", p_ev_v), k=CONT_K, metric=METRIC),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=119101,
    )
    if p_test_cons.ghost is None or p_ref_cons.ghost is None:
        raise RuntimeError("Failed to extract Pendulum test/ref Ghost!")
    p_test_ghost = p_test_cons.ghost
    p_ref_ghost_chart = _ghost_to_local_chart(p_ref_cons.ghost, "pendulum_test_ref_ghost")

    # 2) Lorenz unseen test target (rho=32.0, identical to exp09)
    l_test_w = LorenzWorld(params=LorenzParams(rho=32.0), world_id="lorenz_rho32p00")
    l_tr_a = _sample_continuous_anchors(l_test_w, 600 if quick else 900, 219001)
    l_pr_a = _sample_continuous_anchors(l_test_w, 140 if quick else 180, 219002)
    l_ev_a = _sample_continuous_anchors(l_test_w, 160 if quick else 180, 219003)
    l_gh_a = l_test_w.sample_anchors(CONT_GHOST_N, seed=219004)
    l_tr_v = l_test_w.render_views(l_tr_a)["numeric"]
    l_tr_y = l_test_w.render_targets(l_tr_a, horizon_steps=5)["next_state"]
    l_pr_v = l_test_w.render_views(l_pr_a)["numeric"]
    l_pr_y = l_test_w.render_targets(l_pr_a, horizon_steps=5)["next_state"]
    l_ev_v = l_test_w.render_views(l_ev_a)["numeric"]
    l_ev_y = l_test_w.render_targets(l_ev_a, horizon_steps=5)["next_state"]
    l_ev_gt = l_test_w.ground_truth_chart(l_ev_a, k=CONT_K)

    l_oracles: list[CanonicalTrunkModel] = []
    for o_idx in range(n_oracle_seeds):
        om, ok = _train_continuous_canonical_model(
            adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(l_tr_v.data, dtype=np.float32),
            train_targets=l_tr_y,
            seed=29000 + o_idx,
            epochs=cont_oracle_epochs,
        )
        if not ok:
            raise RuntimeError(f"Lorenz oracle {o_idx} adapter mutated!")
        l_oracles.append(om)
    l_gh_v = l_test_w.render_views(l_gh_a)["numeric"]
    l_test_cons = extract_consensus_ghost(
        l_test_w.world_id,
        [
            build_local_chart(_extract_latent_bundle(l_oracles[0], "l_o0", l_gh_v), k=CONT_K, metric=METRIC),
            build_local_chart(_extract_latent_bundle(l_oracles[1], "l_o1", l_gh_v), k=CONT_K, metric=METRIC),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=219100,
    )
    l_ref_cons = extract_consensus_ghost(
        l_test_w.world_id,
        [
            build_local_chart(_extract_latent_bundle(l_oracles[0], "l_o0", l_ev_v), k=CONT_K, metric=METRIC),
            build_local_chart(_extract_latent_bundle(l_oracles[1], "l_o1", l_ev_v), k=CONT_K, metric=METRIC),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=219101,
    )
    if l_test_cons.ghost is None or l_ref_cons.ghost is None:
        raise RuntimeError("Failed to extract Lorenz test/ref Ghost!")
    l_test_ghost = l_test_cons.ghost
    l_ref_ghost_chart = _ghost_to_local_chart(l_ref_cons.ghost, "lorenz_test_ref_ghost")

    # 3) Modular Z_59 test Ghost + independent oracle models
    m_in_dim = int(m_split["train_v"].data.shape[1])
    m_oracle_jobs = [
        {
            "seed": 39000 + o_idx,
            "steps": modular_oracle_steps,
            "train_x": np.asarray(m_split["train_v"].data, dtype=np.float32),
            "train_y": np.asarray(m_split["train_y"], dtype=np.int64),
            "num_threads": n_threads_worker,
        }
        for o_idx in range(n_oracle_seeds)
    ]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(m_oracle_jobs))) as pool:
        m_oracle_raw = list(pool.map(_train_modular_oracle_worker, m_oracle_jobs))
    m_oracles: list[CanonicalTrunkModel] = []
    for raw in m_oracle_raw:
        if not raw["adapter_frozen_verified"]:
            raise RuntimeError("Modular oracle adapter mutated!")
        m_oracles.append(_reconstruct_modular_model(raw["state_np"], m_in_dim))

    m_test_a = m_world.subsample_anchors(m_split["ghost_pool_a"], n=MODULAR_GHOST_N, seed=539999)
    m_test_v = m_world.render_views(m_test_a)["onehot"]
    m_test_cons = extract_consensus_ghost(
        m_world.world_id,
        [
            build_local_chart(
                _extract_latent_bundle(models_by_domain["modular"][0], "m_c0", m_test_v),
                k=MODULAR_GHOST_K, metric=METRIC,
            ),
            build_local_chart(
                _extract_latent_bundle(models_by_domain["modular"][1], "m_c1", m_test_v),
                k=MODULAR_GHOST_K, metric=METRIC,
            ),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=539900,
    )
    m_ref_cons = extract_consensus_ghost(
        m_world.world_id,
        [
            build_local_chart(
                _extract_latent_bundle(models_by_domain["modular"][0], "m_c0", m_split["geo_v"]),
                k=MODULAR_GHOST_K, metric=METRIC,
            ),
            build_local_chart(
                _extract_latent_bundle(models_by_domain["modular"][1], "m_c1", m_split["geo_v"]),
                k=MODULAR_GHOST_K, metric=METRIC,
            ),
        ],
        min_agreement=CONSENSUS_MIN_AGREEMENT_2BODY,
        mutual=False,
        n_permutations=n_perm_cal,
        seed=539901,
    )
    if m_test_cons.ghost is None or m_ref_cons.ghost is None:
        raise RuntimeError("Failed to extract Modular test/ref Ghost!")
    m_test_ghost = m_test_cons.ghost
    m_ref_ghost_chart = _ghost_to_local_chart(m_ref_cons.ghost, "modular_test_ref_ghost")

    # 4) Maze unseen holdout_tree (braid=0.02, maze_seed=901, 0% overlap with corpus!)
    ht_item = next(it for it in maze_holdout_items if it["key"] == "holdout_tree")
    ht_world = MazeWorld(
        MazeParams(
            grid_size=MAZE_GRID_SIZE,
            braid_ratio=float(ht_item["braid_ratio"]),
            maze_seed=int(ht_item["maze_seed"]),
            n_landmarks=MAZE_N_LANDMARKS,
            walk_length=MAZE_WALK_LENGTH,
            n_fourier_freqs=MAZE_N_FOURIER,
        )
    )
    ht_splits = ht_world.sample_disjoint_splits(MAZE_SPLIT_SIZES, seed=int(ht_item["split_seed"]))
    assert_disjoint_anchor_sets(ht_splits)
    ht_probe_v = ht_world.render_views(ht_splits["probe_train"])["symbolic"]
    ht_probe_y = ht_world.render_targets(ht_splits["probe_train"])["landmark_distances"]
    ht_eval_v = ht_world.render_views(ht_splits["eval"])["symbolic"]
    ht_eval_y = ht_world.render_targets(ht_splits["eval"])["landmark_distances"]
    ht_eval_gt = ht_world.ground_truth_chart(ht_splits["eval"], k=MAZE_K)
    ht_oracle_model = _reconstruct_canonical_maze_model(
        ht_item["can_state_np"], ht_item["sym_dim"], ht_item["out_dim"]
    )
    ht_test_ghost = ht_item["consensus_ghost"]
    if ht_item["eval_ref_ghost"] is None:
        raise RuntimeError("holdout_tree eval_ref_ghost was not computed!")
    ht_ref_ghost_chart = _ghost_to_local_chart(ht_item["eval_ref_ghost"], "maze_holdout_tree_ref_ghost")

    test_ghosts_4w: dict[str, GhostGraph] = {
        "pendulum": p_test_ghost,
        "lorenz": l_test_ghost,
        "modular": m_test_ghost,
        "maze": ht_test_ghost,
    }
    rewired_deg_4w = {
        w: make_rewired_null_ghost(g, seed=610000 + idx, mode="degree_preserving")
        for idx, (w, g) in enumerate(test_ghosts_4w.items())
    }
    rewired_er_4w = {
        w: make_rewired_null_ghost(g, seed=620000 + idx, mode="erdos_renyi")
        for idx, (w, g) in enumerate(test_ghosts_4w.items())
    }

    # Verify WD safetensors checkpoint roundtrip max_abs_diff == 0.0 across all 4 worlds
    wd_rt_per_world: dict[str, float] = {}
    wd_rt_max_diff = 0.0
    for wname in FOUR_WORLDS:
        w_o = diffusion_main.sample_weights(test_ghosts_4w[wname], seed=95000)
        w_r = reloaded_main.sample_weights(test_ghosts_4w[wname], seed=95000)
        d_val = float(np.max(np.abs(w_o - w_r)))
        wd_rt_per_world[wname] = d_val
        if d_val > wd_rt_max_diff:
            wd_rt_max_diff = d_val
    wd_rt_verified = bool(reloaded_main.config == main_wd_cfg and wd_rt_max_diff == 0.0)

    eval_ctx_4w: dict[str, Any] = {
        "pendulum": {
            "probe_v": p_pr_v, "probe_y": p_pr_y,
            "eval_v": p_ev_v, "eval_y": p_ev_y,
            "eval_gt": p_ev_gt, "ref_ghost_chart": p_ref_ghost_chart,
        },
        "lorenz": {
            "probe_v": l_pr_v, "probe_y": l_pr_y,
            "eval_v": l_ev_v, "eval_y": l_ev_y,
            "eval_gt": l_ev_gt, "ref_ghost_chart": l_ref_ghost_chart,
        },
        "modular": {
            "probe_v": m_split["probe_v"], "probe_y": m_split["probe_y"],
            "eval_v": m_split["eval_v"], "eval_y": m_split["eval_y"],
            "geo_v": m_split["geo_v"], "geo_y": m_split["geo_y"],
            "geo_gt_s1": m_split["geo_gt_s1"], "geo_gt_t2": m_split["geo_gt_t2"],
            "ref_ghost_chart": m_ref_ghost_chart,
        },
        "maze": {
            "probe_v": ht_probe_v, "probe_y": ht_probe_y,
            "eval_v": ht_eval_v, "eval_y": ht_eval_y,
            "eval_gt": ht_eval_gt, "ref_ghost_chart": ht_ref_ghost_chart,
        },
    }
    templates_4w: dict[str, CanonicalTrunkModel] = {
        "pendulum": models_by_domain["pendulum"][0],
        "lorenz": models_by_domain["lorenz"][0],
        "modular": models_by_domain["modular"][0],
        "maze": models_by_domain["maze"][0],
    }

    # Build random_init and supervised_oracle runs
    random_init_runs_4w: dict[str, list[dict[str, Any]]] = {}
    for wname in FOUR_WORLDS:
        tmpl = templates_4w[wname]
        ctx = eval_ctx_4w[wname]
        r_runs: list[dict[str, Any]] = []
        for s_val in sample_seeds:
            rm = _build_random_init_model(tmpl, seed=92000 + s_val)
            wn = float(np.linalg.norm(rm.pack_trunk_weights().astype(np.float64)))
            if wname == "modular":
                ev = _evaluate_modular_model(
                    rm, f"rand_{wname}_s{s_val}",
                    ctx["probe_v"], ctx["probe_y"], ctx["eval_v"], ctx["eval_y"],
                    ctx["geo_v"], ctx["geo_y"], ctx["geo_gt_s1"], ctx["geo_gt_t2"],
                    ref_ghost_chart=ctx["ref_ghost_chart"], n_perm_geo=n_perm_cal,
                    seed=73000 + s_val * 19,
                )
            else:
                seed_off = {"pendulum": 71000, "lorenz": 72000, "maze": 73500}[wname]
                ev = _evaluate_regression_model(
                    rm, f"rand_{wname}_s{s_val}",
                    ctx["probe_v"], ctx["probe_y"], ctx["eval_v"], ctx["eval_y"],
                    ctx["eval_gt"], ref_ghost_chart=ctx["ref_ghost_chart"],
                    k=CONT_K, n_perm_eval=n_perm_cal, seed=seed_off + s_val * 19,
                )
            r_runs.append(
                {
                    "sample_seed": int(s_val),
                    "isfinite": bool(ev["finite"]),
                    "ood_diagnostics": None,
                    "trunk_l2": wn,
                    "eval": ev,
                }
            )
        random_init_runs_4w[wname] = r_runs

    oracle_runs_4w: dict[str, list[dict[str, Any]]] = {}
    for wname, o_models in (
        ("pendulum", p_oracles),
        ("lorenz", l_oracles),
        ("modular", m_oracles),
        ("maze", [ht_oracle_model]),
    ):
        ctx = eval_ctx_4w[wname]
        o_runs: list[dict[str, Any]] = []
        for o_idx, om in enumerate(o_models):
            wn = float(np.linalg.norm(om.pack_trunk_weights().astype(np.float64)))
            if wname == "modular":
                ev = _evaluate_modular_model(
                    om, f"oracle_{wname}_s{o_idx}",
                    ctx["probe_v"], ctx["probe_y"], ctx["eval_v"], ctx["eval_y"],
                    ctx["geo_v"], ctx["geo_y"], ctx["geo_gt_s1"], ctx["geo_gt_t2"],
                    ref_ghost_chart=ctx["ref_ghost_chart"], n_perm_geo=n_perm_cal,
                    seed=83000 + o_idx * 19,
                )
            else:
                seed_off = {"pendulum": 81000, "lorenz": 82000, "maze": 84000}[wname]
                ev = _evaluate_regression_model(
                    om, f"oracle_{wname}_s{o_idx}",
                    ctx["probe_v"], ctx["probe_y"], ctx["eval_v"], ctx["eval_y"],
                    ctx["eval_gt"], ref_ghost_chart=ctx["ref_ghost_chart"],
                    k=CONT_K, n_perm_eval=n_perm_cal, seed=seed_off + o_idx * 19,
                )
            o_runs.append(
                {
                    "sample_seed": int(o_idx),
                    "isfinite": bool(ev["finite"]),
                    "ood_diagnostics": None,
                    "trunk_l2": wn,
                    "eval": ev,
                }
            )
        oracle_runs_4w[wname] = o_runs

    main_causal_4w, main_weights_map = _evaluate_4world_wd(
        diffusion=diffusion_main,
        conditions_to_eval=EVAL_CONDITIONS_ORDER,
        sample_seeds=sample_seeds,
        test_ghosts=test_ghosts_4w,
        rewired_deg_ghosts=rewired_deg_4w,
        rewired_er_ghosts=rewired_er_4w,
        templates_by_world=templates_4w,
        eval_ctx=eval_ctx_4w,
        n_perm_eval=n_perm_cal,
        random_init_runs_by_world=random_init_runs_4w,
        oracle_runs_by_world=oracle_runs_4w,
    )
    ofat_causal_4w, ofat_weights_map = _evaluate_4world_wd(
        diffusion=diffusion_ofat_off,
        conditions_to_eval=WD_CONDITIONS_ORDER,
        sample_seeds=sample_seeds,
        test_ghosts=test_ghosts_4w,
        rewired_deg_ghosts=rewired_deg_4w,
        rewired_er_ghosts=rewired_er_4w,
        templates_by_world=templates_4w,
        eval_ctx=eval_ctx_4w,
        n_perm_eval=n_perm_cal,
    )

    ofat_comparison: dict[str, Any] = {}
    matched_max_abs_diff_all = 0.0
    for wname in FOUR_WORLDS:
        pk = _primary_probe_key(wname)
        w_cmp: dict[str, Any] = {}
        for cname in WD_CONDITIONS_ORDER:
            g_on = main_causal_4w[wname]["conditions"][cname]
            g_off = ofat_causal_4w[wname]["conditions"][cname]
            p_on, p_off = _metric_mean(g_on, pk), _metric_mean(g_off, pk)
            w_diffs = [
                float(np.max(np.abs(main_weights_map[(wname, cname, s)] - ofat_weights_map[(wname, cname, s)])))
                for s in sample_seeds
                if (wname, cname, s) in main_weights_map and (wname, cname, s) in ofat_weights_map
            ]
            max_w_diff = float(max(w_diffs)) if w_diffs else None
            if cname == "matched" and max_w_diff is not None and max_w_diff > matched_max_abs_diff_all:
                matched_max_abs_diff_all = max_w_diff
            w_cmp[cname] = {
                "probe_metric": pk,
                "probe_on": p_on,
                "probe_off": p_off,
                "probe_delta_on_minus_off": (p_on - p_off) if (p_on is not None and p_off is not None) else None,
                "weight_max_abs_diff": max_w_diff,
                "ood_gate_on": g_on["ood_diagnostics"]["ood_gate"],
                "ood_gate_off": g_off["ood_diagnostics"]["ood_gate"],
                "raw_rms_norm": g_on["ood_diagnostics"]["raw_rms_norm"],
            }
        ofat_comparison[wname] = w_cmp

    # Print 4-World WD summary
    for wname in FOUR_WORLDS:
        pk = _primary_probe_key(wname)
        gk = _primary_gt_key(wname)
        for cname in EVAL_CONDITIONS_ORDER:
            g = main_causal_4w[wname]["conditions"][cname]
            pv = _metric_mean(g, pk)
            gv = _metric_mean(g, gk)
            ood_g = g["ood_diagnostics"]["ood_gate"] if g["ood_diagnostics"] else None
            ood_str = f"{ood_g:.4f}" if ood_g is not None else "N/A"
            print(
                f"  WD4[{wname:8s}/{cname:17s}]: gate={ood_str}, {pk}={pv:.4f}, {gk}={gv:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Pre-registered Gate Evaluation (R2-G1 .. R2-G6)
    # ------------------------------------------------------------------
    # R2-G1: Maze corpus learnability, 0% overlap, LCC==1, gt_maze_cal > max(Raw) & > Rewired
    g1_per_body: dict[str, bool] = {}
    for it in maze_corpus_items:
        t = it["telemetry"]
        r2_ok = all(float(v) >= 0.80 for v in t["val_r2"].values())
        no_col = all(not bool(v) for v in t["is_collapsed"].values())
        frz_ok = bool(t["adapter_frozen_verified"])
        ov_ok = float(t["split_overlap_ratio"]) == 0.0
        cc_ok = (
            int(t["consensus_ghost"]["n_cc"]) == 1
            and abs(float(t["consensus_ghost"]["largest_component_ratio"]) - 1.0) <= 1e-12
        )
        gt_cal = float(t["consensus_ghost"]["gt_maze_cal"])
        gt_gt_raw = gt_cal > max(float(v) for v in t["raw_3view_gt_cal"].values())
        gt_gt_rew = gt_cal > max(float(v) for v in t["rewired_null_gt_cal"].values())
        g1_per_body[str(it["key"])] = bool(
            r2_ok and no_col and frz_ok and ov_ok and cc_ok and gt_gt_raw and gt_gt_rew
        )
    r2_g1_status = "PASS" if all(g1_per_body.values()) else "FAIL"

    # R2-G2: 3-World Atlas general OOD (k=2 primary)
    lowo_k2 = r1_lowo_validation["primary_k2"]
    g2_lowo_ok = bool(lowo_k2["all_worlds_pass"])
    g2_ho_6 = (
        int(three_world_ood_primary["quadrant_counts"]["known_in_atlas_holdout"]["known_in_atlas"])
        == len(holdout_3w_graphs)
    )
    g2_a2_maze = float(three_world_ood_primary["auroc"]["axis2_maze_vs_rewired_null"]) >= 0.95
    g2_a2_all = float(three_world_ood_primary["auroc"]["axis2_all_structured_vs_rewired_null"]) >= 0.95
    g2_bn_cnt = int(three_world_ood_primary["broken_noise_diagnostics"]["n_broken_noise"])
    g2_bn_ok = g2_bn_cnt >= 17
    r2_g2_status = (
        "PASS" if (g2_lowo_ok and g2_ho_6 and g2_a2_maze and g2_a2_all and g2_bn_ok) else "FAIL"
    )

    # R2-G3: Maze braid_ratio phase transition & fault detection
    b00_curve = next(
        c for c in three_world_ood_primary["phase_transition_curve"]["by_braid_ratio"]
        if abs(float(c["braid_ratio"]) - 0.0) < 1e-9
    )
    b80_curve = next(
        c for c in three_world_ood_primary["phase_transition_curve"]["by_braid_ratio"]
        if abs(float(c["braid_ratio"]) - 0.80) < 1e-9
    )
    g3_b00_frontier = int(b00_curve["n_unknown_frontier"]) == int(b00_curve["n_seeds"])
    g3_ht_frontier = (
        three_world_ood_primary["maze_unseen_holdout_summary"]["holdout_tree"]["quadrant"]
        == "unknown_frontier"
    )
    g3_mono = float(b00_curve["mean_atlas_ood_ratio"]) > float(b80_curve["mean_atlas_ood_ratio"])
    g3_rho = float(three_world_ood_primary["phase_transition_curve"]["spearman_rho_all_corpus"])
    g3_spearman_ok = g3_rho < -0.5
    r2_g3_status = (
        "PASS" if (g3_b00_frontier and g3_ht_frontier and g3_mono and g3_spearman_ok) else "FAIL"
    )

    # R2-G4: 4-World Absorption & Fault Closure
    g4_ht_closed = bool(fault_closure_transitions["holdout_tree"]["closed_to_maze_known"])
    g4_known_6 = n_known_3w_after == len(holdout_3w_graphs)
    g4_bn_ok = bn_rejection_rate_after >= 0.95
    r2_g4_status = "PASS" if (g4_ht_closed and g4_known_6 and g4_bn_ok) else "FAIL"

    # R2-G5: 4-World unified 0-grad WD causality & non-regression
    g5_align_ok = float(align_report.max_forward_discrepancy) <= 1e-3
    g5_sf_ok = corpus_sf_max_abs_diff == 0.0 and wd_rt_verified
    g5_per_world_wins: dict[str, bool] = {}
    for wname in FOUR_WORLDS:
        pk = _primary_probe_key(wname)
        conds = main_causal_4w[wname]["conditions"]
        m_val = _metric_mean(conds["matched"], pk)
        wins = True
        for ctrl in ("rewired_deg", "rewired_er", "swapped"):
            c_val = _metric_mean(conds[ctrl], pk)
            if m_val is None or c_val is None or not (m_val > c_val):
                wins = False
        g5_per_world_wins[wname] = wins
    g5_ofat_bit_inv = matched_max_abs_diff_all == 0.0
    r2_g5_status = (
        "PASS"
        if (g5_align_ok and g5_sf_ok and all(g5_per_world_wins.values()) and g5_ofat_bit_inv)
        else "FAIL"
    )

    gates: dict[str, Any] = {
        "R2-G1": r2_g1_status,
        "R2-G1_details": {
            "n_pass": int(sum(1 for v in g1_per_body.values() if v)),
            "n_total": len(g1_per_body),
            "per_body": g1_per_body,
        },
        "R2-G2": r2_g2_status,
        "R2-G2_details": {
            "r1_lowo_k2_all_pass": g2_lowo_ok,
            "known_holdout_6_of_6": g2_ho_6,
            "axis2_auroc_maze_ge_095": g2_a2_maze,
            "axis2_auroc_all_ge_095": g2_a2_all,
            "broken_noise_count": g2_bn_cnt,
            "broken_noise_18_of_18": g2_bn_cnt == len(noise_18_graphs),
        },
        "R2-G3": r2_g3_status,
        "R2-G3_details": {
            "braid_0p00_all_unknown_frontier": g3_b00_frontier,
            "holdout_tree_unknown_frontier": g3_ht_frontier,
            "mean_ratio_b00_gt_b80": g3_mono,
            "mean_ratio_b00": float(b00_curve["mean_atlas_ood_ratio"]),
            "mean_ratio_b80": float(b80_curve["mean_atlas_ood_ratio"]),
            "spearman_rho_all_corpus": g3_rho,
            "spearman_lt_neg0p5": g3_spearman_ok,
        },
        "R2-G4": r2_g4_status,
        "R2-G4_details": {
            "holdout_tree_closed_to_maze_known": g4_ht_closed,
            "holdout_mid_loop_closed_to_maze_known": bool(
                fault_closure_transitions["holdout_mid_loop"]["closed_to_maze_known"]
            ),
            "known_3world_holdout_6_of_6": g4_known_6,
            "broken_noise_22_rejection_rate": bn_rejection_rate_after,
            "broken_noise_ge_95pct": g4_bn_ok,
        },
        "R2-G5": r2_g5_status,
        "R2-G5_details": {
            "align_max_fwd_diff": float(align_report.max_forward_discrepancy),
            "align_max_fwd_diff_le_1e3": g5_align_ok,
            "corpus_safetensors_roundtrip_max_abs_diff": float(corpus_sf_max_abs_diff),
            "wd_safetensors_roundtrip_max_abs_diff": float(wd_rt_max_diff),
            "per_world_matched_beats_controls": g5_per_world_wins,
            "ofat_matched_max_abs_diff": float(matched_max_abs_diff_all),
            "ofat_in_domain_bit_invariant": g5_ofat_bit_inv,
        },
        "R2-G6": "VERIFY_VIA_PYTEST_AND_HASHES",
    }

    total_elapsed = float(time.perf_counter() - t_start)
    summary: dict[str, Any] = {
        "schema_version": "exp10_maze_ood_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "total_elapsed_sec": total_elapsed,
        "hyperparams": {
            "trunk_config": TRUNK_CFG.to_dict(),
            "trunk_param_count": trunk_param_count,
            "maze_grid_size": MAZE_GRID_SIZE,
            "maze_braid_ratios": list(braid_ratios),
            "maze_seeds": list(MAZE_SEEDS),
            "maze_holdout_specs": list(MAZE_HOLDOUT_SPECS),
            "maze_k": MAZE_K,
            "metric": METRIC,
            "consensus_min_agreement_3body": CONSENSUS_MIN_AGREEMENT_3BODY,
            "ep_canonical": ep_canonical,
            "ep_vision": ep_vision,
            "ep_seq": ep_seq,
            "n_perm_sel": n_perm_sel,
            "n_perm_cal": n_perm_cal,
            "n_null_rewires": n_null_rewires,
            "sample_seeds": list(sample_seeds),
            "optimizers": {
                "maze_canonical_adamw": {
                    "lr": 3e-3,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "weight_decay": 1e-4,
                    "grad_clip_norm": 5.0,
                    "scheduler": "CosineAnnealingLR",
                },
                "modular_oracle_adamw": {
                    "lr": MODULAR_LR,
                    "betas": list(MODULAR_BETAS),
                    "eps": 1e-8,
                    "weight_decay": MODULAR_WD,
                    "steps": modular_oracle_steps,
                },
                "weight_diffusion_adamw": {
                    "lr": main_wd_cfg.lr,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "weight_decay": main_wd_cfg.weight_decay,
                    "grad_clip_norm": main_wd_cfg.grad_clip_norm,
                },
            },
        },
        "maze_corpus": {
            "n_corpus_bodies": len(maze_corpus_items),
            "n_holdout_bodies": len(maze_holdout_items),
            "holdout_vs_corpus_world_overlap_ratio": float(holdout_vs_corpus_world_overlap),
            "corpus_bodies": [it["telemetry"] for it in maze_corpus_items],
            "unseen_holdout_bodies": [it["telemetry"] for it in maze_holdout_items],
        },
        "r1_lowo_validation": r1_lowo_validation,
        "three_world_ood": three_world_ood_primary,
        "four_world_fault_closure": four_world_fault_closure,
        "four_world_wd": {
            "corpus_size": len(ordered_entries),
            "corpus_counts_by_domain": {d: len(models_by_domain[d]) for d in FOUR_WORLDS},
            "alignment": align_dict,
            "per_domain_trunk_l2": per_domain_l2,
            "corpus_safetensors_dir": str(corpus_4w_dir),
            "corpus_manifest_path": str(manifest_4w_path),
            "corpus_safetensors_roundtrip_max_abs_diff": float(corpus_sf_max_abs_diff),
            "svd_reconstruction_ceiling": svd_ceiling_summary,
            "config": main_wd_cfg.to_dict(),
            "model_safetensors_path": str(wd_ckpt_path),
            "checkpoint_roundtrip_verified": wd_rt_verified,
            "checkpoint_roundtrip_max_abs_diff": float(wd_rt_max_diff),
            "checkpoint_roundtrip_per_world": wd_rt_per_world,
            "conditioner_feature_dim": int(diffusion_main._conditioner.feature_dim),
            "train_elapsed_sec": main_wd_elapsed,
            "train_result": main_train_res.to_dict(),
            "causal_evaluation": main_causal_4w,
        },
        "ofat_cond_ood_decay": {
            "config_on": main_wd_cfg.to_dict(),
            "config_off": ofat_wd_cfg.to_dict(),
            "train_elapsed_sec_off": ofat_wd_elapsed,
            "train_result_off": ofat_train_res.to_dict(),
            "matched_max_abs_diff_all_worlds": float(matched_max_abs_diff_all),
            "comparison_on_vs_off": ofat_comparison,
            "causal_evaluation_off": ofat_causal_4w,
        },
        "gates": gates,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[exp10_maze_ood_and_4world] Saved summary to {summary_path} ({total_elapsed:.1f}s)", flush=True)
    print(
        f"[exp10_maze_ood_and_4world] Gates: R2-G1={gates['R2-G1']}, R2-G2={gates['R2-G2']}, "
        f"R2-G3={gates['R2-G3']}, R2-G4={gates['R2-G4']}, R2-G5={gates['R2-G5']}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Project Ghost Batch R2-B: 6-Regime Maze OOD Phase Transition + 4-World Fault Closure & WD"
    )
    parser.add_argument("--quick", action="store_true", help="Run fast smoke verification")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Read-only mode: render 4 PNGs and report.html from existing <output-dir>/summary.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "exp10_maze_ood",
        help="Output directory for summary.json, checkpoints, and OOD detector JSONs",
    )
    args = parser.parse_args(argv)
    if args.render_only:
        from ghost.viz.maze_ood_viewer import render_all_maze_ood_artifacts

        summary_path = args.output_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"summary.json not found for --render-only: {summary_path}")
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        rendered = render_all_maze_ood_artifacts(payload, args.output_dir)
        for name, path in rendered.items():
            print(f"[exp10_maze_ood_and_4world] Rendered {name}: {path}", flush=True)
        return
    run_experiment(quick=bool(args.quick), output_dir=args.output_dir)


if __name__ == "__main__":
    main()
