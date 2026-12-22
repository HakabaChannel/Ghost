"""Batch R1-B: Unified 3-World Conditional Weight Diffusion (exp09_unified_3world_wd).

Trains a strictly balanced 3-world Canonical Trunk corpus (Pendulum, Lorenz, and
Modular Z_59), performs two-stage exact Hungarian Weight Matching, persists aligned
trunks and the fitted ConditionalWeightDiffusion model strictly as ``safetensors``,
evaluates SVD reconstruction ceilings and zero-gradient causal generation across
6 conditions per world (including Degree-Preserving and Erdos-Renyi Rewired Nulls
and supervised oracles), and runs a mandatory OFAT ablation toggling
``cond_ood_decay_scale`` (ON=1.5 vs OFF=None).

Usage:
    python experiments/exp09_unified_3world_wd.py --quick --output-dir /tmp/exp09_quick_check
    python experiments/exp09_unified_3world_wd.py --output-dir artifacts/exp09_unified_3world_wd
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
from ghost.bodies.modular import ModBinaryMLPBody, ModTransformerBody
from ghost.bodies.registry import (
    compute_standardization_stats,
    seed_everything,
    to_float32_tensor,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import AnchorSet, EmbeddingBundle, GhostGraph, LocalChart, ObservationView
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import compute_ghost_fingerprint, evaluate_chart_against_ground_truth
from ghost.genesis import (
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    ConditionalWeightDiffusion,
    GhostConditionConfig,
    OutputHead,
    WeightDiffusionConfig,
    align_canonical_trunk_corpus,
    assert_disjoint_anchor_sets,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
    evaluate_svd_reconstruction_ceiling,
    make_rewired_null_ghost,
    save_canonical_trunk_safetensors,
)
from ghost.viz import render_all_unified_3world_wd_artifacts
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.lorenz.physics import LorenzParams
from ghost.worlds.modular import ModularArithWorld
from ghost.worlds.pendulum import PendulumWorld
from ghost.worlds.pendulum.physics import PendulumParams

_EPS = 1e-12
TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
EXPECTED_TRUNK_PARAMS = 14496
ADAPTER_SEED_CONTINUOUS_3D = 1001
ADAPTER_SEED_MODULAR = 1002
MODULAR_P = 59
MODULAR_TRAIN_FRACTION = 0.5
MODULAR_N_PROBE_TRAIN = 800
MODULAR_N_EVAL = 400
MODULAR_N_GEO = 240
MODULAR_K_GEO = 15
MODULAR_GHOST_N = 240
MODULAR_GHOST_K = 45
CONT_K = 10
CONT_GHOST_N = 160
METRIC = "cosine"
EXPECTED_COND_DIM = 75

# Adopted Modular recipe from pre-run 2-seed label_smoothing check (ls=0.0 vs 0.05).
MODULAR_LR = 3e-3
MODULAR_BETAS = (0.9, 0.98)
MODULAR_WD = 1.0
MODULAR_LABEL_SMOOTHING = 0.0
MODULAR_PRECHECK_SUMMARY: dict[str, Any] = {
    "decision": "adopt_label_smoothing_0.0",
    "reason": (
        "label_smoothing=0.05 degraded Fourier concentration on seed 32000 (0.6013 vs 0.7970), "
        "prevented Grokking on seed 32001 (val_acc=0.0050 vs 1.0000), and increased Trunk L2 "
        "(47.56/57.70 vs 36.34/34.31); label_smoothing=0.0 achieved 2/2 val_acc=1.0000."
    ),
    "settings": {
        "p": MODULAR_P,
        "train_fraction": MODULAR_TRAIN_FRACTION,
        "n_train": 1740,
        "n_probe_train": MODULAR_N_PROBE_TRAIN,
        "n_eval": MODULAR_N_EVAL,
        "n_ghost_pool": 541,
        "lr": MODULAR_LR,
        "betas": list(MODULAR_BETAS),
        "weight_decay": MODULAR_WD,
        "steps": 15000,
    },
    "runs": [
        {"label_smoothing": 0.0, "seed": 32000, "val_acc": 1.0, "peak_val_acc": 1.0, "t90": 3000, "min_post_t90": 0.945, "probe_acc": 0.77, "fourier_top5": 0.797, "trunk_l2": 36.34, "elapsed_sec": 108.1},
        {"label_smoothing": 0.0, "seed": 32001, "val_acc": 1.0, "peak_val_acc": 1.0, "t90": 7500, "min_post_t90": 0.9325, "probe_acc": 0.88, "fourier_top5": 0.8767, "trunk_l2": 34.31, "elapsed_sec": 107.8},
        {"label_smoothing": 0.05, "seed": 32000, "val_acc": 1.0, "peak_val_acc": 1.0, "t90": 6500, "min_post_t90": 1.0, "probe_acc": 1.0, "fourier_top5": 0.6013, "trunk_l2": 47.56, "elapsed_sec": 109.0},
        {"label_smoothing": 0.05, "seed": 32001, "val_acc": 0.005, "peak_val_acc": 0.02, "t90": None, "min_post_t90": None, "probe_acc": 0.045, "fourier_top5": 0.2823, "trunk_l2": 57.7, "elapsed_sec": 108.4},
    ],
}

WORLD_NAMES: tuple[str, ...] = ("pendulum", "lorenz", "modular")
SWAPPED_SOURCE_MAP: dict[str, str] = {
    "pendulum": "lorenz",
    "lorenz": "modular",
    "modular": "pendulum",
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


def _compute_fourier_circle_metrics(
    embeddings: np.ndarray,
    targets: np.ndarray,
    p: int,
) -> dict[str, float]:
    """Pure-NumPy 1D Fourier circle concentration metrics over residue class means."""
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


def _snapshot_module_state(module: nn.Module) -> dict[str, torch.Tensor]:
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


def _ghost_topology_summary(
    ghost: GhostGraph,
    *,
    k: int,
    targets: np.ndarray | None = None,
    p: int | None = None,
) -> dict[str, Any]:
    fp = compute_ghost_fingerprint(ghost, n_eigenvalues=8)
    out: dict[str, Any] = {
        "n_anchors": int(ghost.n_anchors),
        "k": int(k),
        "n_edges": int(ghost.n_edges),
        "density": float(fp.density),
        "n_cc": int(fp.n_connected_components),
        "largest_component_ratio": float(fp.largest_component_ratio),
        "isolated_node_ratio": float(fp.isolated_node_ratio),
        "mean_clustering_coeff": float(fp.mean_clustering_coeff),
        "calibrated_alignment_score": float(ghost.calibrated_alignment_score),
    }
    if targets is not None and p is not None:
        adj = np.asarray(ghost.adjacency_indices, dtype=np.int64)
        tgt = np.asarray(targets, dtype=np.int64)
        total = int(adj.shape[0])
        diff = np.abs(tgt[adj[:, 0]] - tgt[adj[:, 1]])
        d_s1 = np.minimum(diff, int(p) - diff)
        d0 = int(np.count_nonzero(d_s1 == 0))
        d1 = int(np.count_nonzero(d_s1 == 1))
        d2p = int(np.count_nonzero(d_s1 >= 2))
        out["distance_classes"] = {
            "d0_count": d0,
            "d1_count": d1,
            "d2_plus_count": d2p,
            "d0_fraction": float(d0 / max(total, 1)),
            "d1_fraction": float(d1 / max(total, 1)),
            "d2_plus_fraction": float(d2p / max(total, 1)),
            "mean_s1_distance": float(np.mean(d_s1)) if total > 0 else 0.0,
        }
    return out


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


def build_modular_disjoint_splits(
    world: ModularArithWorld,
    *,
    train_fraction: float = MODULAR_TRAIN_FRACTION,
    n_probe_train: int = MODULAR_N_PROBE_TRAIN,
    n_eval: int = MODULAR_N_EVAL,
    n_geo: int = MODULAR_N_GEO,
    k_geo: int = MODULAR_K_GEO,
    min_ghost_pool: int = MODULAR_GHOST_N,
    split_seed: int = 42,
    perm_seed: int = 4242,
    geo_seed: int = 4243,
) -> dict[str, Any]:
    """Build strictly 4-way disjoint anchor splits for Modular arithmetic."""
    m_train_a, m_val_pool = world.sample_split_anchors(train_fraction, seed=split_seed)
    rng_m = np.random.default_rng(perm_seed)
    perm_val = rng_m.permutation(m_val_pool.anchor_ids).astype(np.int64, copy=False)
    n_ghost_pool = int(perm_val.shape[0]) - int(n_probe_train) - int(n_eval)
    if n_ghost_pool < int(min_ghost_pool):
        raise ValueError(
            f"Insufficient ghost_pool size ({n_ghost_pool}) for Modular Ghost extraction ({min_ghost_pool})."
        )
    m_probe_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[:n_probe_train]),
        metadata={"split": "probe_train"},
    )
    m_eval_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[n_probe_train : n_probe_train + n_eval]),
        metadata={"split": "eval"},
    )
    m_ghost_pool_a = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.sort(perm_val[n_probe_train + n_eval :]),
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

    train_views, train_y = world.render_views(m_train_a), world.targets_for_anchors(m_train_a)
    probe_views, probe_y = world.render_views(m_probe_a), world.targets_for_anchors(m_probe_a)
    eval_views, eval_y = world.render_views(m_eval_a), world.targets_for_anchors(m_eval_a)

    unique_probe_classes = int(np.unique(probe_y).shape[0])
    if unique_probe_classes != world.p:
        raise RuntimeError(
            f"Modular probe_train must cover all {world.p} classes, got {unique_probe_classes}."
        )

    rng_geo = np.random.default_rng(geo_seed)
    geo_ids = np.sort(rng_geo.choice(m_eval_a.anchor_ids, size=n_geo, replace=False)).astype(np.int64)
    geo_a = AnchorSet(world_id=world.world_id, anchor_ids=geo_ids, metadata={"split": "holdout_geo"})
    geo_views, geo_y = world.render_views(geo_a), world.targets_for_anchors(geo_a)
    geo_gt_s1 = world.ground_truth_chart(geo_a, k=k_geo)
    geo_gt_t2 = world.torus_ground_truth_chart(geo_a, k=k_geo)

    return {
        "train_anchors": m_train_a,
        "probe_anchors": m_probe_a,
        "eval_anchors": m_eval_a,
        "ghost_pool_anchors": m_ghost_pool_a,
        "geo_anchors": geo_a,
        "train_views": train_views,
        "train_y": train_y,
        "probe_views": probe_views,
        "probe_y": probe_y,
        "eval_views": eval_views,
        "eval_y": eval_y,
        "geo_views": geo_views,
        "geo_y": geo_y,
        "geo_gt_s1": geo_gt_s1,
        "geo_gt_t2": geo_gt_t2,
        "probe_train_unique_classes": unique_probe_classes,
    }


def compute_pca_2d(
    matrix: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    components: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pure-NumPy centered SVD 2D projection returning coordinates and variance ratios."""
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"Expected 2D non-empty matrix, got shape {x.shape}.")
    if not bool(np.all(np.isfinite(x))):
        raise ValueError("PCA input matrix must contain only finite values.")

    if mean is None or components is None:
        if x.shape[0] < 2:
            raise ValueError("Fitting 2D PCA requires at least 2 rows.")
        mu = np.mean(x, axis=0)
        centered = x - mu[None, :]
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        energy = svals ** 2
        total = float(np.sum(energy))
        comp = np.zeros((2, x.shape[1]), dtype=np.float64)
        evr = [0.0, 0.0]
        n_keep = min(2, int(vt.shape[0]))
        comp[:n_keep] = vt[:n_keep]
        if total > _EPS:
            for i in range(n_keep):
                evr[i] = float(energy[i] / total)
    else:
        mu = np.asarray(mean, dtype=np.float64)
        comp = np.asarray(components, dtype=np.float64)
        centered = x - mu[None, :]
        evr = [0.0, 0.0]

    coords = centered @ comp.T
    return {
        "coords": coords,
        "mean": mu,
        "components": comp,
        "explained_variance_ratio": evr,
        "cumulative_2d": float(sum(evr)),
    }


def _sample_continuous_anchors(
    world: PendulumWorld | LorenzWorld,
    n: int,
    seed: int,
) -> AnchorSet:
    if isinstance(world, PendulumWorld):
        return world.sample_uniform_anchors(n=n, seed=seed)
    return world.sample_anchors(n=n, seed=seed)


def _train_continuous_canonical_model(
    *,
    trunk_cfg: CanonicalTrunkConfig,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int = 64,
    lr: float = 3e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 5.0,
) -> tuple[CanonicalTrunkModel, dict[str, Any]]:
    input_mean, input_std = compute_standardization_stats(train_inputs)
    target_mean, target_std = compute_standardization_stats(train_targets)

    adapter = build_frozen_orthogonal_input_adapter(
        int(train_inputs.shape[1]),
        trunk_cfg.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=True,
    )
    adapter.set_input_stats(input_mean, input_std)
    before_adapter_sd = _snapshot_module_state(adapter)

    rng = seed_everything(seed)
    trunk = CanonicalMLPTrunk(trunk_cfg)
    head = OutputHead(
        trunk_cfg.latent_dim,
        int(train_targets.shape[1]),
        task_type="regression",
        use_target_norm=True,
    )
    head.set_target_stats(target_mean, target_std)
    model = CanonicalTrunkModel(adapter, trunk, head)
    init_trunk_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))

    trainable_params = list(model.trunk.parameters()) + list(model.output_head.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        betas=betas,
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=float(lr) * 0.02,
    )
    loss_fn = nn.MSELoss()

    x_t = to_float32_tensor(train_inputs)
    y_norm_t = to_float32_tensor((train_targets - target_mean) / target_std)
    n_samples = int(x_t.shape[0])
    eff_batch = min(batch_size, n_samples)

    t0 = time.perf_counter()
    model.train()
    model.input_adapter.eval()
    final_loss = float("nan")
    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        epoch_loss_sum = 0.0
        for start in range(0, n_samples, eff_batch):
            idx = torch.from_numpy(perm[start : start + eff_batch].astype(np.int64))
            xb = x_t[idx]
            yb = y_norm_t[idx]
            optimizer.zero_grad(set_to_none=True)
            pred_norm = model.forward_normalized(xb)
            loss = loss_fn(pred_norm, yb)
            loss.backward()
            if grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
            optimizer.step()
            epoch_loss_sum += float(loss.item()) * int(xb.shape[0])
        scheduler.step()
        final_loss = epoch_loss_sum / float(n_samples)
    elapsed = float(time.perf_counter() - t0)
    model.eval()

    final_trunk_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))
    adapter_frozen_ok = _verify_adapter_frozen(model, before_adapter_sd)
    return model, {
        "seed": int(seed),
        "adapter_seed": int(adapter_seed),
        "trunk_config": trunk_cfg.to_dict(),
        "trunk_param_count": int(sum(p.numel() for p in model.trunk.parameters())),
        "initial_trunk_weight_l2": init_trunk_l2,
        "final_trunk_weight_l2": final_trunk_l2,
        "elapsed_sec": elapsed,
        "final_train_norm_mse": float(final_loss),
        "adapter_frozen_verified": adapter_frozen_ok,
        "optimizer": {
            "name": "AdamW",
            "lr": float(lr),
            "betas": [float(betas[0]), float(betas[1])],
            "weight_decay": float(weight_decay),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "grad_clip_norm": float(grad_clip_norm),
            "scheduler": "CosineAnnealingLR(eta_min=0.02*lr)",
        },
    }


def _train_modular_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for deterministic parallel Modular trunk training."""
    torch.set_num_threads(int(job.get("num_threads", 2)))
    trunk_cfg = CanonicalTrunkConfig.from_dict(job["trunk_cfg"])
    train_inputs = np.asarray(job["train_inputs"], dtype=np.float32)
    train_targets = np.asarray(job["train_targets"], dtype=np.int64)
    eval_inputs = np.asarray(job["eval_inputs"], dtype=np.float32)
    eval_targets = np.asarray(job["eval_targets"], dtype=np.int64)
    num_classes = int(job["num_classes"])
    seed = int(job["seed"])
    adapter_seed = int(job["adapter_seed"])
    steps = int(job["steps"])
    lr = float(job["lr"])
    betas = (float(job["betas"][0]), float(job["betas"][1]))
    weight_decay = float(job["weight_decay"])
    label_smoothing = float(job["label_smoothing"])
    eval_every = int(job["eval_every"])

    adapter = build_frozen_orthogonal_input_adapter(
        int(train_inputs.shape[1]),
        trunk_cfg.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=False,
    )
    before_adapter_sd = _snapshot_module_state(adapter)

    seed_everything(seed)
    trunk = CanonicalMLPTrunk(trunk_cfg)
    head = OutputHead(
        trunk_cfg.latent_dim,
        num_classes,
        task_type="classification",
        use_target_norm=False,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    init_trunk_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))

    trainable_params = list(model.trunk.parameters()) + list(model.output_head.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    x_tr = to_float32_tensor(train_inputs)
    y_tr = _to_int64_tensor(train_targets)
    x_ev = to_float32_tensor(eval_inputs)
    y_ev = _to_int64_tensor(eval_targets)

    history: list[dict[str, float | int]] = []
    t0 = time.perf_counter()

    def _eval_ckpt(step_idx: int) -> None:
        model.eval()
        with torch.no_grad():
            tr_logits = model(x_tr)
            tr_loss = float(F.cross_entropy(tr_logits, y_tr).item())
            tr_acc = float((torch.argmax(tr_logits, dim=-1) == y_tr).double().mean().item())
            ev_logits = model(x_ev)
            ev_loss = float(F.cross_entropy(ev_logits, y_ev).item())
            ev_acc = float((torch.argmax(ev_logits, dim=-1) == y_ev).double().mean().item())
        history.append(
            {
                "step": int(step_idx),
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": ev_loss,
                "val_acc": ev_acc,
            }
        )
        model.train()
        model.input_adapter.eval()

    model.train()
    model.input_adapter.eval()
    _eval_ckpt(0)
    for step_idx in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_tr)
        loss = F.cross_entropy(logits, y_tr, label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()
        if step_idx % eval_every == 0 or step_idx == steps:
            _eval_ckpt(step_idx)

    elapsed = float(time.perf_counter() - t0)
    model.eval()
    final_trunk_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))
    adapter_frozen_ok = _verify_adapter_frozen(model, before_adapter_sd)

    t90: int | None = None
    for rec in history:
        if float(rec["val_acc"]) >= 0.90:
            t90 = int(rec["step"])
            break
    peak_val_acc = float(max(float(rec["val_acc"]) for rec in history))
    min_post_t90 = (
        float(min(float(rec["val_acc"]) for rec in history if int(rec["step"]) >= t90))
        if t90 is not None
        else None
    )

    state_np = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    meta = {
        "seed": seed,
        "adapter_seed": adapter_seed,
        "trunk_config": trunk_cfg.to_dict(),
        "trunk_param_count": int(sum(p.numel() for p in model.trunk.parameters())),
        "initial_trunk_weight_l2": init_trunk_l2,
        "final_trunk_weight_l2": final_trunk_l2,
        "elapsed_sec": elapsed,
        "final_train_acc": float(history[-1]["train_acc"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_acc": float(history[-1]["val_acc"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "peak_val_acc": peak_val_acc,
        "time_to_grokking_90": t90,
        "min_post_t90_val_acc": min_post_t90,
        "adapter_frozen_verified": adapter_frozen_ok,
        "optimizer": {
            "name": "AdamW",
            "lr": lr,
            "betas": [betas[0], betas[1]],
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "steps": steps,
            "batch_mode": "full_batch",
            "eval_every": eval_every,
        },
        "curve_summary_every_1000": [
            rec for rec in history if int(rec["step"]) % 1000 == 0 or int(rec["step"]) == steps
        ],
    }
    return {"body_id": job["body_id"], "state_np": state_np, "meta": meta}


def _reconstruct_modular_model(
    state_np: Mapping[str, np.ndarray],
    input_dim: int,
    num_classes: int,
    trunk_cfg: CanonicalTrunkConfig,
    adapter_seed: int,
) -> CanonicalTrunkModel:
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        trunk_cfg.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=False,
    )
    trunk = CanonicalMLPTrunk(trunk_cfg)
    head = OutputHead(
        trunk_cfg.latent_dim,
        num_classes,
        task_type="classification",
        use_target_norm=False,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    sd = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in state_np.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _continuous_lobo_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker training LOBO teachers & extracting Ghosts for one continuous world."""
    torch.set_num_threads(int(job.get("num_threads", 2)))
    world_kind = str(job["world_kind"])
    param_val = float(job["param_val"])
    world_id = str(job["world_id"])
    prefix = str(job["prefix"])
    horizon_steps = int(job["horizon_steps"])
    seed_base = int(job["seed_base"])
    k = int(job["k"])
    n_ghost = int(job["n_ghost"])
    corpus_ghost_seeds = [int(s) for s in job["corpus_ghost_seeds"]]
    test_ghost_seed = job.get("test_ghost_seed")
    eval_anchor_ids_raw = job.get("eval_anchor_ids")
    eval_anchor_seed = job.get("eval_anchor_seed")
    n_eval = int(job.get("n_eval", 180))
    n_teacher_train = int(job["n_teacher_train"])
    n_layer_sel = int(job["n_layer_sel"])
    ep_map = {str(mk): int(mv) for mk, mv in job["teacher_epochs"].items()}
    n_perm_sel = int(job["n_perm_sel"])
    n_perm_ghost = int(job["n_perm_ghost"])

    world: PendulumWorld | LorenzWorld
    if world_kind == "pendulum":
        world = PendulumWorld(params=PendulumParams(length=param_val), world_id=world_id)
    elif world_kind == "lorenz":
        world = LorenzWorld(params=LorenzParams(rho=param_val), world_id=world_id)
    else:
        raise ValueError(f"Unsupported world_kind={world_kind!r}.")

    train_anchors = _sample_continuous_anchors(world, n_teacher_train, seed_base + 1)
    train_views = world.render_views(train_anchors)
    train_targets = world.render_targets(train_anchors, horizon_steps=horizon_steps)["next_state"]

    seq_in_dim = int(train_views["sequence"].data.shape[-1])
    t_vis = VisionCNNBody(
        body_id=f"{prefix}_teacher_vision",
        in_channels=2,
        image_size=world.image_size,
        output_dim=3,
        init_seed=seed_base + 201,
    )
    t_seq = HistorySeqBody(
        body_id=f"{prefix}_teacher_seq",
        sequence_length=world.sequence_length,
        input_dim=seq_in_dim,
        output_dim=3,
        init_seed=seed_base + 301,
    )
    sel_anchors = _sample_continuous_anchors(world, n_layer_sel, seed_base + 401)
    sel_views = world.render_views(sel_anchors)
    sel_targets = world.render_targets(sel_anchors, horizon_steps=horizon_steps)["next_state"]

    teacher_info: dict[str, Any] = {}
    layer_charts: dict[str, dict[str, LocalChart]] = {}
    teachers = (("image", t_vis, seed_base + 211), ("sequence", t_seq, seed_base + 311))
    for vk, body, fit_seed in teachers:
        t0 = time.perf_counter()
        body.fit(train_views[vk], train_targets, seed=fit_seed, epochs=int(ep_map[vk]))
        elapsed = float(time.perf_counter() - t0)
        preds = body.predict(sel_views[vk])  # type: ignore[attr-defined]
        reg = compute_regression_metrics(sel_targets, preds)
        teacher_info[body.body_id] = {
            "modality": vk,
            "epochs": int(ep_map[vk]),
            "elapsed_sec": elapsed,
            "sel_r2": float(reg["r2"]),
            "sel_mse": float(reg["mse"]),
        }
        layers = list(body.spec().layer_dims.keys())
        embs = body.extract_embeddings(sel_views[vk], layers)
        layer_charts[body.body_id] = {
            lname: build_local_chart(b, k=k, metric=METRIC) for lname, b in embs.items()
        }

    sel_res = select_best_ghost_layers(
        layer_charts, n_permutations=n_perm_sel, seed=seed_base + 450
    )
    selected_layers = dict(sel_res.selected_layers)

    def _extract_on_anchors(g_anchors: AnchorSet, perm_seed: int) -> GhostGraph:
        g_views = world.render_views(g_anchors)
        charts = []
        for vk, body, _ in teachers:
            lname = selected_layers[body.body_id]
            emb = body.extract_embeddings(g_views[vk], [lname])[lname]
            charts.append(build_local_chart(emb, k=k, metric=METRIC))
        cons = extract_consensus_ghost(
            world_id=world.world_id,
            charts=charts,
            min_agreement=0.67,
            mutual=False,
            n_permutations=n_perm_ghost,
            seed=perm_seed,
        )
        if cons.ghost is None:
            raise RuntimeError(
                f"Consensus Ghost returned None for {world.world_id!r} (perm_seed={perm_seed})."
            )
        return cons.ghost

    corpus_ghosts: list[GhostGraph] = []
    for g_seed in corpus_ghost_seeds:
        ga = _sample_continuous_anchors(world, n_ghost, g_seed)
        corpus_ghosts.append(_extract_on_anchors(ga, g_seed + 50))

    test_ghost: GhostGraph | None = None
    if test_ghost_seed is not None:
        ta = _sample_continuous_anchors(world, n_ghost, int(test_ghost_seed))
        test_ghost = _extract_on_anchors(ta, int(test_ghost_seed) + 50)

    ref_eval_ghost: GhostGraph | None = None
    if eval_anchor_seed is not None:
        ea = _sample_continuous_anchors(world, n_eval, int(eval_anchor_seed))
        ref_eval_ghost = _extract_on_anchors(ea, int(eval_anchor_seed) + 50)
    elif eval_anchor_ids_raw is not None:
        ea = AnchorSet(world_id=world.world_id, anchor_ids=np.asarray(eval_anchor_ids_raw))
        ref_eval_ghost = _extract_on_anchors(ea, seed_base + 991)

    return {
        "world_kind": world_kind,
        "param_val": param_val,
        "world_id": world_id,
        "selected_layers": selected_layers,
        "teachers": teacher_info,
        "lobo_excluded": ["NumericMLP", "CanonicalTrunk"],
        "corpus_ghost_seeds": corpus_ghost_seeds,
        "corpus_ghosts": corpus_ghosts,
        "corpus_ghosts_topology": [_ghost_topology_summary(g, k=k) for g in corpus_ghosts],
        "test_ghost_seed": int(test_ghost_seed) if test_ghost_seed is not None else None,
        "test_ghost": test_ghost,
        "test_ghost_topology": _ghost_topology_summary(test_ghost, k=k) if test_ghost is not None else None,
        "ref_eval_ghost": ref_eval_ghost,
        "ref_eval_ghost_topology": (
            _ghost_topology_summary(ref_eval_ghost, k=k) if ref_eval_ghost is not None else None
        ),
    }


def _train_modular_lobo_teacher_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker training one Modular LOBO teacher and returning embeddings."""
    torch.set_num_threads(int(job.get("num_threads", 2)))
    arch = str(job["arch"])
    p = int(job["p"])
    world_id = str(job["world_id"])
    seed = int(job["seed"])
    steps = int(job["steps"])
    train_data = np.asarray(job["train_data"])
    train_ids = np.asarray(job["train_ids"], dtype=np.int64)
    train_targets = np.asarray(job["train_targets"], dtype=np.int64)
    eval_data = np.asarray(job["eval_data"])
    eval_ids = np.asarray(job["eval_ids"], dtype=np.int64)
    eval_targets = np.asarray(job["eval_targets"], dtype=np.int64)
    emb_queries = job["emb_queries"]  # dict[str, tuple[data, ids]]

    if arch == "transformer":
        body_id = "r1b_mod_teacher_transformer"
        mod = "tokens"
        body: Any = ModTransformerBody(
            p=p,
            body_id=body_id,
            world_id=world_id,
            init_seed=seed,
            default_steps=steps,
            default_lr=1e-3,
            default_betas=(0.9, 0.98),
            default_weight_decay=1.0,
        )
    elif arch == "binary":
        body_id = "r1b_mod_teacher_binary"
        mod = "binary"
        body = ModBinaryMLPBody(
            p=p,
            body_id=body_id,
            world_id=world_id,
            init_seed=seed,
            default_steps=steps,
            default_lr=1e-3,
            default_betas=(0.9, 0.98),
            default_weight_decay=1.0,
        )
    else:
        raise ValueError(f"Unsupported Modular teacher arch={arch!r}.")

    tr_view = ObservationView(
        view_name=mod,
        modality=mod,
        anchor_ids=train_ids,
        data=train_data,
    )
    ev_view = ObservationView(
        view_name=mod,
        modality=mod,
        anchor_ids=eval_ids,
        data=eval_data,
    )

    t0 = time.perf_counter()
    body.fit(
        tr_view,
        train_targets,
        seed=seed,
        steps=steps,
        lr=1e-3,
        betas=(0.9, 0.98),
        weight_decay=1.0,
    )
    elapsed = float(time.perf_counter() - t0)
    tr_acc, _ = body.evaluate_accuracy(tr_view, train_targets)
    ev_acc, _ = body.evaluate_accuracy(ev_view, eval_targets)

    extracted: dict[str, EmbeddingBundle] = {}
    for qname, (qdata, qids) in emb_queries.items():
        qview = ObservationView(
            view_name=mod,
            modality=mod,
            anchor_ids=np.asarray(qids, dtype=np.int64),
            data=np.asarray(qdata),
        )
        extracted[qname] = body.extract_embeddings(qview, ["latent"])["latent"]

    return {
        "body_id": body_id,
        "info": {
            "architecture": body.ARCHITECTURE,
            "modality": mod,
            "seed": seed,
            "steps": steps,
            "lr": 1e-3,
            "betas": [0.9, 0.98],
            "weight_decay": 1.0,
            "elapsed_sec": elapsed,
            "train_acc": float(tr_acc),
            "eval_acc": float(ev_acc),
        },
        "embeddings": extracted,
    }


def _evaluate_continuous_model(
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
    metric: str,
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
            p_emb,
            probe_targets,
            e_emb,
            eval_targets,
            ridge_alpha=1e-2,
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
        chart = build_local_chart(e_emb, k=k, metric=metric)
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
    p: int,
    k_geo: int,
    k_ghost: int,
    metric: str,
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
            p_emb,
            probe_targets,
            e_emb,
            eval_targets,
            num_classes=p,
            ridge_alpha=1e-2,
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

    fourier = _compute_fourier_circle_metrics(g_emb.embeddings, geo_targets, p)
    ref_ghost_cal_val: float | None = None
    try:
        g_chart = build_local_chart(g_emb, k=k_geo, metric=metric)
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
            g_chart_ref = build_local_chart(g_emb, k=k_ghost, metric=metric)
            rg_cal = calibrate_pair(
                g_chart_ref,
                ref_ghost_chart,
                n_permutations=n_perm_geo,
                seed=seed + 3,
                mode="jaccard",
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
        "weight_l2_norm": _scalar_summary([float(r["weight_l2_norm"]) for r in ok_runs]) if ok_runs else None,
        "weight_l2_ratio_to_own_corpus_mean": (
            _scalar_summary([float(r["weight_l2_ratio_to_own_corpus_mean"]) for r in ok_runs])
            if ok_runs
            else None
        ),
        "weight_l2_ratio_to_all_corpus_mean": (
            _scalar_summary([float(r["weight_l2_ratio_to_all_corpus_mean"]) for r in ok_runs])
            if ok_runs
            else None
        ),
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
    if world_name in ("pendulum", "lorenz"):
        out["frozen_probe_r2"] = (
            _scalar_summary([float(e["frozen_probe_r2"]) for e in fin_eval]) if fin_eval else None
        )
        out["holdout_r2"] = (
            _scalar_summary([float(e["holdout_r2"]) for e in fin_eval]) if fin_eval else None
        )
        out["gt_cal"] = _scalar_summary([float(e["gt_cal"]) for e in fin_eval]) if fin_eval else None
    else:
        out["frozen_probe_accuracy"] = (
            _scalar_summary([float(e["frozen_probe_accuracy"]) for e in fin_eval]) if fin_eval else None
        )
        out["val_acc"] = _scalar_summary([float(e["val_acc"]) for e in fin_eval]) if fin_eval else None
        out["gt_s1_cal"] = (
            _scalar_summary([float(e["gt_s1_cal"]) for e in fin_eval]) if fin_eval else None
        )
        out["fourier_top5"] = (
            _scalar_summary([float(e["fourier"]["top5_energy_ratio"]) for e in fin_eval])
            if fin_eval
            else None
        )
    return out


def _primary_probe_key(world_name: str) -> str:
    return "frozen_probe_r2" if world_name in ("pendulum", "lorenz") else "frozen_probe_accuracy"


def _primary_gt_key(world_name: str) -> str:
    return "gt_cal" if world_name in ("pendulum", "lorenz") else "gt_s1_cal"


def _metric_mean(group: Mapping[str, Any], key: str) -> float | None:
    entry = group.get(key)
    if isinstance(entry, Mapping) and "mean" in entry:
        val = float(entry["mean"])
        return val if math.isfinite(val) else None
    return None


def evaluate_go_pivot_gates(
    causal_eval: Mapping[str, Any],
    *,
    roundtrip_verified: bool,
    all_adapters_frozen: bool,
) -> dict[str, Any]:
    """Mechanically evaluate Go/Pivot gates honestly without modifying thresholds."""
    controls = ("random_init", "swapped", "rewired_deg", "rewired_er")
    per_world: dict[str, Any] = {}
    passed_gates: list[str] = []
    failed_gates: list[str] = []

    if roundtrip_verified:
        passed_gates.append("safetensors_roundtrip_verified")
    else:
        failed_gates.append("safetensors_roundtrip_verified")

    if all_adapters_frozen:
        passed_gates.append("all_adapters_frozen_verified")
    else:
        failed_gates.append("all_adapters_frozen_verified")

    for wname in WORLD_NAMES:
        conds = causal_eval[wname]["conditions"]
        matched = conds["matched"]
        probe_key = _primary_probe_key(wname)
        gt_key = _primary_gt_key(wname)
        m_probe = _metric_mean(matched, probe_key)
        m_rg = _metric_mean(matched, "ref_ghost_calibrated_alignment")
        m_gt = _metric_mean(matched, gt_key)
        m_ratio = _metric_mean(matched, "weight_l2_ratio_to_own_corpus_mean")

        all_finite = all(int(c["n_ok"]) == int(c["n_seeds"]) for c in conds.values())
        matched_non_collapsed = matched.get("any_collapsed") is False
        matched_l2_ok = m_ratio is not None and (0.3 <= m_ratio <= 2.5)
        stability_ok = all_finite and matched_non_collapsed and matched_l2_ok

        comparisons: dict[str, Any] = {}
        probe_wins_all = True
        structural_wins_all_non_random = True
        for ctrl in controls:
            c_grp = conds[ctrl]
            c_probe = _metric_mean(c_grp, probe_key)
            c_rg = _metric_mean(c_grp, "ref_ghost_calibrated_alignment")
            c_gt = _metric_mean(c_grp, gt_key)
            p_margin = (m_probe - c_probe) if (m_probe is not None and c_probe is not None) else None
            rg_margin = (m_rg - c_rg) if (m_rg is not None and c_rg is not None) else None
            gt_margin = (m_gt - c_gt) if (m_gt is not None and c_gt is not None) else None
            p_win = p_margin is not None and p_margin > 0.0
            rg_win = rg_margin is not None and rg_margin > 0.0
            gt_win = gt_margin is not None and gt_margin > 0.0
            if not p_win:
                probe_wins_all = False
            if ctrl != "random_init" and not rg_win:
                structural_wins_all_non_random = False
            comparisons[f"matched_vs_{ctrl}"] = {
                "probe_metric": probe_key,
                "probe_margin": p_margin,
                "probe_win": p_win,
                "ref_ghost_margin": rg_margin,
                "ref_ghost_win": rg_win,
                "gt_metric": gt_key,
                "gt_margin": gt_margin,
                "gt_win": gt_win,
            }

        world_pass = stability_ok and probe_wins_all and structural_wins_all_non_random
        for flag_name, flag_val in (
            (f"{wname}.stability", stability_ok),
            (f"{wname}.probe_beats_all_controls", probe_wins_all),
            (f"{wname}.ref_ghost_beats_non_random_controls", structural_wins_all_non_random),
        ):
            if flag_val:
                passed_gates.append(flag_name)
            else:
                failed_gates.append(flag_name)

        per_world[wname] = {
            "all_conditions_finite": all_finite,
            "matched_non_collapsed": matched_non_collapsed,
            "matched_l2_ratio_own": m_ratio,
            "matched_l2_ratio_in_0p3_2p5": matched_l2_ok,
            "stability_ok": stability_ok,
            "probe_beats_all_controls": probe_wins_all,
            "ref_ghost_beats_non_random_controls": structural_wins_all_non_random,
            "world_go": world_pass,
            "comparisons": comparisons,
        }

    overall_go = (
        roundtrip_verified
        and all_adapters_frozen
        and all(bool(per_world[w]["world_go"]) for w in WORLD_NAMES)
    )
    return {
        "overall_go": overall_go,
        "verdict": "GO" if overall_go else "PARTIAL_OR_PIVOT_REVIEW",
        "gate_criteria": {
            "stability": "n_ok == n_seeds across all 6 conditions, matched not collapsed, 0.3 <= weight_l2_ratio_own <= 2.5",
            "probe_beats_all_controls": "matched mean probe metric > each of (random_init, swapped, rewired_deg, rewired_er)",
            "ref_ghost_beats_non_random_controls": "matched mean ref_ghost_calibrated_alignment > each of (swapped, rewired_deg, rewired_er)",
            "safetensors_roundtrip_verified": "loaded safetensors model matches original sample_weights within 1e-6",
            "all_adapters_frozen_verified": "all corpus & oracle frozen adapters bit-identical with grad is None",
        },
        "per_world": per_world,
        "passed_gates": passed_gates,
        "failed_gates": failed_gates,
    }


def _evaluate_wd_model_across_worlds(
    *,
    diffusion: ConditionalWeightDiffusion,
    conditions_to_eval: Sequence[str],
    sample_seeds: Sequence[int],
    test_ghosts: Mapping[str, GhostGraph],
    rewired_deg_ghosts: Mapping[str, GhostGraph],
    rewired_er_ghosts: Mapping[str, GhostGraph],
    templates_by_world: Mapping[str, CanonicalTrunkModel],
    eval_ctx: Mapping[str, Any],
    own_corpus_mean_l2: Mapping[str, float],
    all_corpus_mean_l2: float,
    n_perm_eval: int,
    random_init_runs_by_world: Mapping[str, list[dict[str, Any]]] | None = None,
    oracle_runs_by_world: Mapping[str, list[dict[str, Any]]] | None = None,
    collect_generated_weights: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    causal_out: dict[str, Any] = {}
    generated_records: list[dict[str, Any]] = []

    for wname in WORLD_NAMES:
        swap_w = SWAPPED_SOURCE_MAP[wname]
        tmpl = templates_by_world[wname]
        cond_ghost_map = {
            "matched": test_ghosts[wname],
            "swapped": test_ghosts[swap_w],
            "rewired_deg": rewired_deg_ghosts[wname],
            "rewired_er": rewired_er_ghosts[wname],
        }
        w_res: dict[str, Any] = {
            "swapped_source_world": swap_w,
            "own_corpus_trunk_l2_mean": float(own_corpus_mean_l2[wname]),
            "all_corpus_trunk_l2_mean": float(all_corpus_mean_l2),
            "evaluation_head_note": (
                "frozen_probe_*, ref_ghost_calibrated_alignment, and gt_* depend only on trunk latent; "
                "holdout_r2/val_acc use aligned domain representative reference input_adapter/output_head."
            ),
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

                wn = float(np.linalg.norm(gen_w.astype(np.float64)))
                if collect_generated_weights:
                    generated_records.append(
                        {
                            "world": wname,
                            "condition": cname,
                            "sample_seed": int(s_val),
                            "weight_vector": gen_w.astype(np.float64),
                            "weight_l2_norm": wn,
                        }
                    )
                recon_m = _clone_model_with_trunk_weights(tmpl, gen_w)
                if wname in ("pendulum", "lorenz"):
                    ctx = eval_ctx[wname]
                    ev = _evaluate_continuous_model(
                        recon_m,
                        f"wd_{wname}_{cname}_s{s_val}",
                        ctx["probe_v"],
                        ctx["probe_y"],
                        ctx["eval_v"],
                        ctx["eval_y"],
                        ctx["eval_gt"],
                        ref_ghost_chart=ctx["ref_ghost_chart"],
                        k=CONT_K,
                        metric=METRIC,
                        n_perm_eval=n_perm_eval,
                        seed=(74000 if wname == "pendulum" else 75000) + int(s_val) * 19,
                    )
                else:
                    ctx = eval_ctx["modular"]
                    ev = _evaluate_modular_model(
                        recon_m,
                        f"wd_{wname}_{cname}_s{s_val}",
                        ctx["probe_v"],
                        ctx["probe_y"],
                        ctx["eval_v"],
                        ctx["eval_y"],
                        ctx["geo_v"],
                        ctx["geo_y"],
                        ctx["geo_gt_s1"],
                        ctx["geo_gt_t2"],
                        ref_ghost_chart=ctx["ref_ghost_chart"],
                        p=MODULAR_P,
                        k_geo=MODULAR_K_GEO,
                        k_ghost=MODULAR_GHOST_K,
                        metric=METRIC,
                        n_perm_geo=n_perm_eval,
                        seed=76000 + int(s_val) * 19,
                    )
                runs.append(
                    {
                        "sample_seed": int(s_val),
                        "isfinite": bool(ev["finite"]),
                        "ood_diagnostics": ood_diag,
                        "weight_l2_norm": wn,
                        "weight_l2_ratio_to_own_corpus_mean": float(
                            wn / max(float(own_corpus_mean_l2[wname]), _EPS)
                        ),
                        "weight_l2_ratio_to_all_corpus_mean": float(
                            wn / max(float(all_corpus_mean_l2), _EPS)
                        ),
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
    return causal_out, generated_records


def _anchor_overlap_stats(target: GhostGraph, refs: Sequence[GhostGraph]) -> dict[str, float]:
    t_set = set(int(x) for x in target.anchor_ids.tolist())
    denom = max(len(t_set), 1)
    ratios = [
        float(len(t_set.intersection(int(x) for x in r.anchor_ids.tolist())) / denom)
        for r in refs
    ]
    return {
        "mean_overlap_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "max_overlap_ratio": float(np.max(ratios)) if ratios else 0.0,
        "min_overlap_ratio": float(np.min(ratios)) if ratios else 0.0,
    }


def _make_run_settings(*, quick: bool) -> dict[str, Any]:
    if quick:
        return {
            "mode": "quick",
            "pendulum_lengths": (0.6, 1.0, 2.0),
            "pendulum_test_length": 1.5,
            "lorenz_rhos": (26.0, 30.0, 38.0),
            "lorenz_test_rho": 32.0,
            "n_seeds_per_cont_param": 2,
            "n_modular_models": 6,
            "n_oracle_seeds": 2,
            "cont_n_train": 600,
            "cont_n_probe": 140,
            "cont_n_eval": 160,
            "cont_epochs": 30,
            "modular_steps": 1500,
            "modular_eval_every": 250,
            "n_teacher_train": 280,
            "n_layer_sel": 80,
            "teacher_epochs": {"image": 15, "sequence": 20},
            "modular_teacher_steps": 1500,
            "n_perm_sel": 20,
            "n_perm_ghost": 25,
            "n_perm_eval": 30,
            "svd_latent_dims": (4, 8, 12, 16),
            "wd_latent_dim": 12,
            "wd_diffusion_steps": 25,
            "wd_epochs": 300,
            "wd_batch_size": 9,
            "sample_seeds": (0, 1, 2),
            "max_workers": min(4, max(1, (os.cpu_count() or 2) // 2)),
        }
    return {
        "mode": "full",
        "pendulum_lengths": (0.6, 0.8, 1.0, 1.2, 1.8, 2.0),
        "pendulum_test_length": 1.5,
        "lorenz_rhos": (26.0, 28.0, 30.0, 34.0, 36.0, 38.0),
        "lorenz_test_rho": 32.0,
        "n_seeds_per_cont_param": 2,
        "n_modular_models": 12,
        "n_oracle_seeds": 3,
        "cont_n_train": 900,
        "cont_n_probe": 180,
        "cont_n_eval": 180,
        "cont_epochs": 85,
        "modular_steps": 15000,
        "modular_eval_every": 250,
        "n_teacher_train": 600,
        "n_layer_sel": 140,
        "teacher_epochs": {"image": 40, "sequence": 50},
        "modular_teacher_steps": 6000,
        "n_perm_sel": 30,
        "n_perm_ghost": 40,
        "n_perm_eval": 80,
        "svd_latent_dims": (8, 16, 24, 32),
        "wd_latent_dim": 24,
        "wd_diffusion_steps": 40,
        "wd_epochs": 1000,
        "wd_batch_size": 18,
        "sample_seeds": (0, 1, 2, 3, 4),
        "max_workers": min(6, max(1, (os.cpu_count() or 2) // 2)),
    }


def run_experiment(*, output_dir: Path, quick: bool = False) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = output_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    cfg = _make_run_settings(quick=quick)
    max_workers = int(cfg["max_workers"])
    n_threads_worker = max(1, min(2, (os.cpu_count() or 2) // max(max_workers, 1)))

    trunk_param_count = int(sum(p.numel() for p in CanonicalMLPTrunk(TRUNK_CFG).parameters()))
    if trunk_param_count != EXPECTED_TRUNK_PARAMS:
        raise RuntimeError(
            f"Unexpected CanonicalMLPTrunk param count: {trunk_param_count} (expected {EXPECTED_TRUNK_PARAMS})."
        )

    n_per_world = int(cfg["n_modular_models"])
    print(
        f"=== exp09_unified_3world_wd ({cfg['mode']}) | {3 * n_per_world} models "
        f"({n_per_world}/{n_per_world}/{n_per_world}) | workers={max_workers} ===",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [1/6] Prepare Worlds & Strictly Disjoint Splits
    # ------------------------------------------------------------------
    p_lengths: tuple[float, ...] = tuple(cfg["pendulum_lengths"])
    p_test_L = float(cfg["pendulum_test_length"])
    l_rhos: tuple[float, ...] = tuple(cfg["lorenz_rhos"])
    l_test_rho = float(cfg["lorenz_test_rho"])
    n_cont_seeds = int(cfg["n_seeds_per_cont_param"])

    p_worlds: dict[float, PendulumWorld] = {}
    p_splits: dict[float, dict[str, Any]] = {}
    for idx, lv in enumerate((*p_lengths, p_test_L)):
        wid = f"pendulum_L{lv:.2f}".replace(".", "p")
        w = PendulumWorld(params=PendulumParams(length=lv), world_id=wid)
        base = 110000 + idx * 1000
        tr_a = _sample_continuous_anchors(w, int(cfg["cont_n_train"]), base + 1)
        pr_a = _sample_continuous_anchors(w, int(cfg["cont_n_probe"]), base + 2)
        ev_a = _sample_continuous_anchors(w, int(cfg["cont_n_eval"]), base + 3)
        p_worlds[lv] = w
        p_splits[lv] = {
            "world": w,
            "world_id": wid,
            "seed_base": base,
            "train_a": tr_a,
            "probe_a": pr_a,
            "eval_a": ev_a,
            "train_v": w.render_views(tr_a)["numeric"],
            "train_y": w.render_targets(tr_a, horizon_steps=1)["next_state"],
            "probe_v": w.render_views(pr_a)["numeric"],
            "probe_y": w.render_targets(pr_a, horizon_steps=1)["next_state"],
            "eval_v": w.render_views(ev_a)["numeric"],
            "eval_y": w.render_targets(ev_a, horizon_steps=1)["next_state"],
            "eval_gt": w.ground_truth_chart(ev_a, k=CONT_K),
        }

    l_worlds: dict[float, LorenzWorld] = {}
    l_splits: dict[float, dict[str, Any]] = {}
    for idx, rv in enumerate((*l_rhos, l_test_rho)):
        wid = f"lorenz_rho{rv:.2f}".replace(".", "p")
        w = LorenzWorld(params=LorenzParams(rho=rv), world_id=wid)
        base = 210000 + idx * 1000
        tr_a = _sample_continuous_anchors(w, int(cfg["cont_n_train"]), base + 1)
        pr_a = _sample_continuous_anchors(w, int(cfg["cont_n_probe"]), base + 2)
        ev_a = _sample_continuous_anchors(w, int(cfg["cont_n_eval"]), base + 3)
        l_worlds[rv] = w
        l_splits[rv] = {
            "world": w,
            "world_id": wid,
            "seed_base": base,
            "train_a": tr_a,
            "probe_a": pr_a,
            "eval_a": ev_a,
            "train_v": w.render_views(tr_a)["numeric"],
            "train_y": w.render_targets(tr_a, horizon_steps=5)["next_state"],
            "probe_v": w.render_views(pr_a)["numeric"],
            "probe_y": w.render_targets(pr_a, horizon_steps=5)["next_state"],
            "eval_v": w.render_views(ev_a)["numeric"],
            "eval_y": w.render_targets(ev_a, horizon_steps=5)["next_state"],
            "eval_gt": w.ground_truth_chart(ev_a, k=CONT_K),
        }

    m_world = ModularArithWorld(p=MODULAR_P, operation="add")
    m_split = build_modular_disjoint_splits(
        m_world,
        train_fraction=MODULAR_TRAIN_FRACTION,
        n_probe_train=MODULAR_N_PROBE_TRAIN,
        n_eval=MODULAR_N_EVAL,
        n_geo=MODULAR_N_GEO,
        k_geo=MODULAR_K_GEO,
        min_ghost_pool=MODULAR_GHOST_N,
    )

    # ------------------------------------------------------------------
    # [2/6] Train LOBO Teachers & Extract Ghosts (strictly excluding NumericMLP / onehot / CanonicalTrunk)
    # ------------------------------------------------------------------
    print("[1/6] Training LOBO teachers & extracting Ghosts across all 3 worlds...", flush=True)
    cont_lobo_jobs: list[dict[str, Any]] = []
    for idx, lv in enumerate(p_lengths):
        sp = p_splits[lv]
        sbase = 510000 + idx * 1000
        cont_lobo_jobs.append(
            {
                "world_kind": "pendulum",
                "param_val": float(lv),
                "world_id": sp["world_id"],
                "prefix": f"r1b_{sp['world_id']}",
                "horizon_steps": 1,
                "seed_base": sbase,
                "k": CONT_K,
                "n_ghost": CONT_GHOST_N,
                "corpus_ghost_seeds": [sbase + 900 + s for s in range(n_cont_seeds)],
                "test_ghost_seed": None,
                "eval_anchor_seed": None,
                "n_eval": int(cfg["cont_n_eval"]),
                "n_teacher_train": int(cfg["n_teacher_train"]),
                "n_layer_sel": int(cfg["n_layer_sel"]),
                "teacher_epochs": cfg["teacher_epochs"],
                "n_perm_sel": int(cfg["n_perm_sel"]),
                "n_perm_ghost": int(cfg["n_perm_ghost"]),
                "num_threads": n_threads_worker,
            }
        )
    # Unseen Pendulum test target (L=1.5)
    p_test_sp = p_splits[p_test_L]
    cont_lobo_jobs.append(
        {
            "world_kind": "pendulum",
            "param_val": float(p_test_L),
            "world_id": p_test_sp["world_id"],
            "prefix": f"r1b_test_{p_test_sp['world_id']}",
            "horizon_steps": 1,
            "seed_base": 519000,
            "k": CONT_K,
            "n_ghost": CONT_GHOST_N,
            "corpus_ghost_seeds": [],
            "test_ghost_seed": 519900,
            "eval_anchor_seed": int(p_test_sp["seed_base"]) + 3,
            "n_eval": int(cfg["cont_n_eval"]),
            "n_teacher_train": int(cfg["n_teacher_train"]),
            "n_layer_sel": int(cfg["n_layer_sel"]),
            "teacher_epochs": cfg["teacher_epochs"],
            "n_perm_sel": int(cfg["n_perm_sel"]),
            "n_perm_ghost": int(cfg["n_perm_ghost"]),
            "num_threads": n_threads_worker,
        }
    )

    for idx, rv in enumerate(l_rhos):
        sp = l_splits[rv]
        sbase = 520000 + idx * 1000
        cont_lobo_jobs.append(
            {
                "world_kind": "lorenz",
                "param_val": float(rv),
                "world_id": sp["world_id"],
                "prefix": f"r1b_{sp['world_id']}",
                "horizon_steps": 5,
                "seed_base": sbase,
                "k": CONT_K,
                "n_ghost": CONT_GHOST_N,
                "corpus_ghost_seeds": [sbase + 900 + s for s in range(n_cont_seeds)],
                "test_ghost_seed": None,
                "eval_anchor_seed": None,
                "n_eval": int(cfg["cont_n_eval"]),
                "n_teacher_train": int(cfg["n_teacher_train"]),
                "n_layer_sel": int(cfg["n_layer_sel"]),
                "teacher_epochs": cfg["teacher_epochs"],
                "n_perm_sel": int(cfg["n_perm_sel"]),
                "n_perm_ghost": int(cfg["n_perm_ghost"]),
                "num_threads": n_threads_worker,
            }
        )
    # Unseen Lorenz test target (rho=32.0)
    l_test_sp = l_splits[l_test_rho]
    cont_lobo_jobs.append(
        {
            "world_kind": "lorenz",
            "param_val": float(l_test_rho),
            "world_id": l_test_sp["world_id"],
            "prefix": f"r1b_test_{l_test_sp['world_id']}",
            "horizon_steps": 5,
            "seed_base": 529000,
            "k": CONT_K,
            "n_ghost": CONT_GHOST_N,
            "corpus_ghost_seeds": [],
            "test_ghost_seed": 529900,
            "eval_anchor_seed": int(l_test_sp["seed_base"]) + 3,
            "n_eval": int(cfg["cont_n_eval"]),
            "n_teacher_train": int(cfg["n_teacher_train"]),
            "n_layer_sel": int(cfg["n_layer_sel"]),
            "teacher_epochs": cfg["teacher_epochs"],
            "n_perm_sel": int(cfg["n_perm_sel"]),
            "n_perm_ghost": int(cfg["n_perm_ghost"]),
            "num_threads": n_threads_worker,
        }
    )

    p_ghosts_by_L: dict[float, list[GhostGraph]] = {}
    l_ghosts_by_rho: dict[float, list[GhostGraph]] = {}
    p_lobo_diag: dict[str, Any] = {}
    l_lobo_diag: dict[str, Any] = {}
    p_test_ghost: GhostGraph | None = None
    p_ref_eval_ghost: GhostGraph | None = None
    l_test_ghost: GhostGraph | None = None
    l_ref_eval_ghost: GhostGraph | None = None

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_continuous_lobo_worker, cont_lobo_jobs):
            wk = res["world_kind"]
            pv = float(res["param_val"])
            diag_entry = {
                "world_id": res["world_id"],
                "param_val": pv,
                "selected_layers": res["selected_layers"],
                "teachers": res["teachers"],
                "lobo_excluded": res["lobo_excluded"],
                "corpus_ghost_seeds": res["corpus_ghost_seeds"],
                "corpus_ghosts_topology": res["corpus_ghosts_topology"],
                "test_ghost_seed": res["test_ghost_seed"],
                "test_ghost_topology": res["test_ghost_topology"],
                "ref_eval_ghost_topology": res["ref_eval_ghost_topology"],
            }
            if wk == "pendulum":
                p_lobo_diag[res["world_id"]] = diag_entry
                if res["test_ghost"] is not None:
                    p_test_ghost = res["test_ghost"]
                    p_ref_eval_ghost = res["ref_eval_ghost"]
                else:
                    p_ghosts_by_L[pv] = list(res["corpus_ghosts"])
            else:
                l_lobo_diag[res["world_id"]] = diag_entry
                if res["test_ghost"] is not None:
                    l_test_ghost = res["test_ghost"]
                    l_ref_eval_ghost = res["ref_eval_ghost"]
                else:
                    l_ghosts_by_rho[pv] = list(res["corpus_ghosts"])

    assert p_test_ghost is not None and p_ref_eval_ghost is not None
    assert l_test_ghost is not None and l_ref_eval_ghost is not None
    print("  Continuous LOBO Ghosts complete (Pendulum + Lorenz + unseen test targets).", flush=True)

    # Modular LOBO teachers (tokens + binary, strictly excluding onehot)
    m_corpus_ghost_seeds = [530900 + i for i in range(n_per_world)]
    m_test_ghost_seed = 539999
    m_query_anchors: dict[str, AnchorSet] = {"ref_eval_geo": m_split["geo_anchors"]}
    for s_val in (*m_corpus_ghost_seeds, m_test_ghost_seed):
        m_query_anchors[f"g_{s_val}"] = m_world.subsample_anchors(
            m_split["ghost_pool_anchors"], n=MODULAR_GHOST_N, seed=s_val
        )
    m_query_views_by_mod: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        "tokens": {},
        "binary": {},
    }
    m_query_targets: dict[str, np.ndarray] = {}
    for qname, qa in m_query_anchors.items():
        qvs = m_world.render_views(qa)
        m_query_targets[qname] = m_world.targets_for_anchors(qa)
        for mod in ("tokens", "binary"):
            m_query_views_by_mod[mod][qname] = (
                np.array(qvs[mod].data, copy=True),
                np.asarray(qa.anchor_ids, dtype=np.int64),
            )

    mod_teacher_jobs = [
        {
            "arch": "transformer",
            "p": MODULAR_P,
            "world_id": m_world.world_id,
            "seed": 530011,
            "steps": int(cfg["modular_teacher_steps"]),
            "train_data": np.array(m_split["train_views"]["tokens"].data, copy=True),
            "train_ids": np.asarray(m_split["train_anchors"].anchor_ids, dtype=np.int64),
            "train_targets": np.asarray(m_split["train_y"], dtype=np.int64),
            "eval_data": np.array(m_split["eval_views"]["tokens"].data, copy=True),
            "eval_ids": np.asarray(m_split["eval_anchors"].anchor_ids, dtype=np.int64),
            "eval_targets": np.asarray(m_split["eval_y"], dtype=np.int64),
            "emb_queries": m_query_views_by_mod["tokens"],
            "num_threads": n_threads_worker,
        },
        {
            "arch": "binary",
            "p": MODULAR_P,
            "world_id": m_world.world_id,
            "seed": 530022,
            "steps": int(cfg["modular_teacher_steps"]),
            "train_data": np.array(m_split["train_views"]["binary"].data, copy=True),
            "train_ids": np.asarray(m_split["train_anchors"].anchor_ids, dtype=np.int64),
            "train_targets": np.asarray(m_split["train_y"], dtype=np.int64),
            "eval_data": np.array(m_split["eval_views"]["binary"].data, copy=True),
            "eval_ids": np.asarray(m_split["eval_anchors"].anchor_ids, dtype=np.int64),
            "eval_targets": np.asarray(m_split["eval_y"], dtype=np.int64),
            "emb_queries": m_query_views_by_mod["binary"],
            "num_threads": n_threads_worker,
        },
    ]

    # Run Modular LOBO teachers AND Modular corpus + oracle trunks in parallel!
    print("[2/6] Training Modular LOBO teachers & all 3-world corpus/oracle trunks...", flush=True)
    m_corpus_jobs: list[dict[str, Any]] = []
    for idx in range(n_per_world):
        m_corpus_jobs.append(
            {
                "body_id": f"modular_p59_seed{idx:02d}",
                "trunk_cfg": TRUNK_CFG.to_dict(),
                "adapter_seed": ADAPTER_SEED_MODULAR,
                "train_inputs": np.asarray(m_split["train_views"]["onehot"].data, dtype=np.float32),
                "train_targets": np.asarray(m_split["train_y"], dtype=np.int64),
                "eval_inputs": np.asarray(m_split["eval_views"]["onehot"].data, dtype=np.float32),
                "eval_targets": np.asarray(m_split["eval_y"], dtype=np.int64),
                "num_classes": MODULAR_P,
                "seed": 32000 + idx,
                "steps": int(cfg["modular_steps"]),
                "lr": MODULAR_LR,
                "betas": MODULAR_BETAS,
                "weight_decay": MODULAR_WD,
                "label_smoothing": MODULAR_LABEL_SMOOTHING,
                "eval_every": int(cfg["modular_eval_every"]),
                "num_threads": n_threads_worker,
            }
        )
    m_oracle_jobs: list[dict[str, Any]] = []
    for idx in range(int(cfg["n_oracle_seeds"])):
        m_oracle_jobs.append(
            {
                "body_id": f"modular_oracle_p59_seed{idx:02d}",
                "trunk_cfg": TRUNK_CFG.to_dict(),
                "adapter_seed": ADAPTER_SEED_MODULAR,
                "train_inputs": np.asarray(m_split["train_views"]["onehot"].data, dtype=np.float32),
                "train_targets": np.asarray(m_split["train_y"], dtype=np.int64),
                "eval_inputs": np.asarray(m_split["eval_views"]["onehot"].data, dtype=np.float32),
                "eval_targets": np.asarray(m_split["eval_y"], dtype=np.int64),
                "num_classes": MODULAR_P,
                "seed": 39000 + idx,
                "steps": int(cfg["modular_steps"]),
                "lr": MODULAR_LR,
                "betas": MODULAR_BETAS,
                "weight_decay": MODULAR_WD,
                "label_smoothing": MODULAR_LABEL_SMOOTHING,
                "eval_every": int(cfg["modular_eval_every"]),
                "num_threads": n_threads_worker,
            }
        )

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        fut_teachers = [pool.submit(_train_modular_lobo_teacher_worker, j) for j in mod_teacher_jobs]
        fut_m_corpus = [pool.submit(_train_modular_worker, j) for j in m_corpus_jobs]
        fut_m_oracle = [pool.submit(_train_modular_worker, j) for j in m_oracle_jobs]

        mod_teacher_results = [f.result() for f in fut_teachers]
        m_corpus_raw = [f.result() for f in fut_m_corpus]
        m_oracle_raw = [f.result() for f in fut_m_oracle]

    m_teacher_info = {r["body_id"]: r["info"] for r in mod_teacher_results}
    for bid, info in m_teacher_info.items():
        print(
            f"  [Modular teacher] {bid}: train_acc={info['train_acc']:.4f}, "
            f"eval_acc={info['eval_acc']:.4f}, t={info['elapsed_sec']:.1f}s",
            flush=True,
        )

    def _extract_mod_ghost(qname: str, perm_seed: int) -> tuple[GhostGraph, dict[str, Any]]:
        qa = m_query_anchors[qname]
        qt = m_query_targets[qname]
        gt_s1 = m_world.ground_truth_chart(qa, k=MODULAR_GHOST_K)
        charts = [
            build_local_chart(r["embeddings"][qname], k=MODULAR_GHOST_K, metric=METRIC)
            for r in mod_teacher_results
        ]
        cons = extract_consensus_ghost(
            world_id=m_world.world_id,
            charts=charts,
            min_agreement=0.67,
            mutual=False,
            n_permutations=int(cfg["n_perm_ghost"]),
            seed=perm_seed,
        )
        if cons.ghost is None:
            raise RuntimeError(f"Modular consensus Ghost returned None for {qname!r}.")
        ghost = cons.ghost
        g_chart = _ghost_to_local_chart(ghost, source_id=f"mod_ghost_{qname}")
        gt_cal = calibrate_pair(
            g_chart, gt_s1, n_permutations=int(cfg["n_perm_ghost"]), seed=perm_seed + 101, mode="jaccard"
        )
        topo = _ghost_topology_summary(ghost, k=MODULAR_GHOST_K, targets=qt, p=MODULAR_P)
        topo["gt_s1_cal"] = float(gt_cal.calibrated_score)
        topo["gt_s1_p_value"] = float(gt_cal.p_value)
        topo["query_name"] = qname
        return ghost, topo

    m_ghosts: list[GhostGraph] = []
    m_corpus_ghost_topos: list[dict[str, Any]] = []
    for s_val in m_corpus_ghost_seeds:
        g, t = _extract_mod_ghost(f"g_{s_val}", s_val + 77)
        t["anchor_seed"] = int(s_val)
        m_ghosts.append(g)
        m_corpus_ghost_topos.append(t)

    m_test_ghost, m_test_ghost_topo = _extract_mod_ghost(
        f"g_{m_test_ghost_seed}", m_test_ghost_seed + 77
    )
    m_test_ghost_topo["anchor_seed"] = int(m_test_ghost_seed)
    m_ref_eval_ghost, m_ref_eval_ghost_topo = _extract_mod_ghost("ref_eval_geo", 539555)
    m_test_overlap_stats = _anchor_overlap_stats(m_test_ghost, m_ghosts)

    # Convert reference eval Ghosts on test/holdout_geo anchors to LocalCharts
    p_ref_ghost_chart = _ghost_to_local_chart(p_ref_eval_ghost, "pendulum_test_ref_ghost")
    l_ref_ghost_chart = _ghost_to_local_chart(l_ref_eval_ghost, "lorenz_test_ref_ghost")
    m_ref_ghost_chart = _ghost_to_local_chart(m_ref_eval_ghost, "modular_geo_ref_ghost")

    # Train continuous corpus + oracle models (fast on CPU)
    p_models: list[CanonicalTrunkModel] = []
    p_ids: list[str] = []
    p_meta_list: list[dict[str, Any]] = []
    p_records: list[dict[str, Any]] = []
    p_ghosts_ordered: list[GhostGraph] = []
    for p_idx, lv in enumerate(p_lengths):
        sp = p_splits[lv]
        for s_idx in range(n_cont_seeds):
            bid = f"{sp['world_id']}_seed{s_idx:02d}"
            seed_val = 12000 + p_idx * 10 + s_idx
            mod, meta = _train_continuous_canonical_model(
                trunk_cfg=TRUNK_CFG,
                adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                train_inputs=np.asarray(sp["train_v"].data, dtype=np.float32),
                train_targets=sp["train_y"],
                seed=seed_val,
                epochs=int(cfg["cont_epochs"]),
            )
            ev = _evaluate_continuous_model(
                mod,
                bid,
                sp["probe_v"],
                sp["probe_y"],
                sp["eval_v"],
                sp["eval_y"],
                sp["eval_gt"],
                ref_ghost_chart=None,
                k=CONT_K,
                metric=METRIC,
                n_perm_eval=int(cfg["n_perm_eval"]),
                seed=13000 + p_idx * 50 + s_idx * 17,
            )
            p_models.append(mod)
            p_ids.append(bid)
            p_meta_list.append({"world_id": sp["world_id"], "parameter_name": "length", "parameter_value": float(lv), "seed": seed_val})
            p_records.append({"body_id": bid, "parameter_value": float(lv), "training": meta, "eval": ev})
            p_ghosts_ordered.append(p_ghosts_by_L[lv][s_idx])

    l_models: list[CanonicalTrunkModel] = []
    l_ids: list[str] = []
    l_meta_list: list[dict[str, Any]] = []
    l_records: list[dict[str, Any]] = []
    l_ghosts_ordered: list[GhostGraph] = []
    for r_idx, rv in enumerate(l_rhos):
        sp = l_splits[rv]
        for s_idx in range(n_cont_seeds):
            bid = f"{sp['world_id']}_seed{s_idx:02d}"
            seed_val = 22000 + r_idx * 10 + s_idx
            mod, meta = _train_continuous_canonical_model(
                trunk_cfg=TRUNK_CFG,
                adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
                train_inputs=np.asarray(sp["train_v"].data, dtype=np.float32),
                train_targets=sp["train_y"],
                seed=seed_val,
                epochs=int(cfg["cont_epochs"]),
            )
            ev = _evaluate_continuous_model(
                mod,
                bid,
                sp["probe_v"],
                sp["probe_y"],
                sp["eval_v"],
                sp["eval_y"],
                sp["eval_gt"],
                ref_ghost_chart=None,
                k=CONT_K,
                metric=METRIC,
                n_perm_eval=int(cfg["n_perm_eval"]),
                seed=23000 + r_idx * 50 + s_idx * 17,
            )
            l_models.append(mod)
            l_ids.append(bid)
            l_meta_list.append({"world_id": sp["world_id"], "parameter_name": "rho", "parameter_value": float(rv), "seed": seed_val})
            l_records.append({"body_id": bid, "parameter_value": float(rv), "training": meta, "eval": ev})
            l_ghosts_ordered.append(l_ghosts_by_rho[rv][s_idx])

    m_models: list[CanonicalTrunkModel] = []
    m_ids: list[str] = []
    m_meta_list: list[dict[str, Any]] = []
    m_records: list[dict[str, Any]] = []
    m_in_dim = int(m_split["train_views"]["onehot"].data.shape[1])
    for idx, raw in enumerate(m_corpus_raw):
        bid = str(raw["body_id"])
        mod = _reconstruct_modular_model(
            raw["state_np"], m_in_dim, MODULAR_P, TRUNK_CFG, ADAPTER_SEED_MODULAR
        )
        ev = _evaluate_modular_model(
            mod,
            bid,
            m_split["probe_views"]["onehot"],
            m_split["probe_y"],
            m_split["eval_views"]["onehot"],
            m_split["eval_y"],
            m_split["geo_views"]["onehot"],
            m_split["geo_y"],
            m_split["geo_gt_s1"],
            m_split["geo_gt_t2"],
            ref_ghost_chart=m_ref_ghost_chart,
            p=MODULAR_P,
            k_geo=MODULAR_K_GEO,
            k_ghost=MODULAR_GHOST_K,
            metric=METRIC,
            n_perm_geo=int(cfg["n_perm_eval"]),
            seed=33000 + idx * 17,
        )
        m_models.append(mod)
        m_ids.append(bid)
        m_meta_list.append({"world_id": m_world.world_id, "parameter_name": "seed", "parameter_value": int(raw["meta"]["seed"]), "seed": int(raw["meta"]["seed"])})
        m_records.append({"body_id": bid, "training": raw["meta"], "eval": ev})
        print(
            f"  {bid}: val={ev['val_acc']:.4f}, probe={ev['frozen_probe_accuracy']:.4f}, "
            f"F5={ev['fourier']['top5_energy_ratio']:.4f}, L2={raw['meta']['final_trunk_weight_l2']:.2f}, "
            f"t90={raw['meta']['time_to_grokking_90']}, frozen={raw['meta']['adapter_frozen_verified']}",
            flush=True,
        )

    # Train supervised oracle baselines (NEVER fed into alignment, corpus/, or WeightDiffusion!)
    oracle_models_adapter_ok: list[bool] = []
    p_oracle_runs: list[dict[str, Any]] = []
    l_oracle_runs: list[dict[str, Any]] = []
    m_oracle_runs: list[dict[str, Any]] = []
    for idx in range(int(cfg["n_oracle_seeds"])):
        pm, pmeta = _train_continuous_canonical_model(
            trunk_cfg=TRUNK_CFG,
            adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(p_test_sp["train_v"].data, dtype=np.float32),
            train_targets=p_test_sp["train_y"],
            seed=19000 + idx,
            epochs=int(cfg["cont_epochs"]),
        )
        oracle_models_adapter_ok.append(bool(pmeta["adapter_frozen_verified"]))
        pev = _evaluate_continuous_model(
            pm,
            f"oracle_pendulum_s{idx}",
            p_test_sp["probe_v"],
            p_test_sp["probe_y"],
            p_test_sp["eval_v"],
            p_test_sp["eval_y"],
            p_test_sp["eval_gt"],
            ref_ghost_chart=p_ref_ghost_chart,
            k=CONT_K,
            metric=METRIC,
            n_perm_eval=int(cfg["n_perm_eval"]),
            seed=81000 + idx * 19,
        )
        p_oracle_runs.append(
            {
                "sample_seed": idx,
                "isfinite": bool(pev["finite"]),
                "weight_l2_norm": float(pmeta["final_trunk_weight_l2"]),
                "adapter_frozen_verified": bool(pmeta["adapter_frozen_verified"]),
                "eval": pev,
            }
        )

        lm, lmeta = _train_continuous_canonical_model(
            trunk_cfg=TRUNK_CFG,
            adapter_seed=ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(l_test_sp["train_v"].data, dtype=np.float32),
            train_targets=l_test_sp["train_y"],
            seed=29000 + idx,
            epochs=int(cfg["cont_epochs"]),
        )
        oracle_models_adapter_ok.append(bool(lmeta["adapter_frozen_verified"]))
        lev = _evaluate_continuous_model(
            lm,
            f"oracle_lorenz_s{idx}",
            l_test_sp["probe_v"],
            l_test_sp["probe_y"],
            l_test_sp["eval_v"],
            l_test_sp["eval_y"],
            l_test_sp["eval_gt"],
            ref_ghost_chart=l_ref_ghost_chart,
            k=CONT_K,
            metric=METRIC,
            n_perm_eval=int(cfg["n_perm_eval"]),
            seed=82000 + idx * 19,
        )
        l_oracle_runs.append(
            {
                "sample_seed": idx,
                "isfinite": bool(lev["finite"]),
                "weight_l2_norm": float(lmeta["final_trunk_weight_l2"]),
                "adapter_frozen_verified": bool(lmeta["adapter_frozen_verified"]),
                "eval": lev,
            }
        )

    for idx, raw in enumerate(m_oracle_raw):
        oracle_models_adapter_ok.append(bool(raw["meta"]["adapter_frozen_verified"]))
        mm = _reconstruct_modular_model(
            raw["state_np"], m_in_dim, MODULAR_P, TRUNK_CFG, ADAPTER_SEED_MODULAR
        )
        mev = _evaluate_modular_model(
            mm,
            str(raw["body_id"]),
            m_split["probe_views"]["onehot"],
            m_split["probe_y"],
            m_split["eval_views"]["onehot"],
            m_split["eval_y"],
            m_split["geo_views"]["onehot"],
            m_split["geo_y"],
            m_split["geo_gt_s1"],
            m_split["geo_gt_t2"],
            ref_ghost_chart=m_ref_ghost_chart,
            p=MODULAR_P,
            k_geo=MODULAR_K_GEO,
            k_ghost=MODULAR_GHOST_K,
            metric=METRIC,
            n_perm_geo=int(cfg["n_perm_eval"]),
            seed=83000 + idx * 19,
        )
        m_oracle_runs.append(
            {
                "sample_seed": idx,
                "isfinite": bool(mev["finite"]),
                "weight_l2_norm": float(raw["meta"]["final_trunk_weight_l2"]),
                "adapter_frozen_verified": bool(raw["meta"]["adapter_frozen_verified"]),
                "eval": mev,
            }
        )

    all_corpus_adapters_frozen = all(
        bool(r["training"]["adapter_frozen_verified"])
        for r in (*p_records, *l_records, *m_records)
    )
    all_adapters_frozen_verified = all_corpus_adapters_frozen and all(oracle_models_adapter_ok)

    # ------------------------------------------------------------------
    # [3/6] Two-Stage Hungarian Alignment & safetensors Persistence
    # ------------------------------------------------------------------
    print(f"[3/6] Two-stage Hungarian alignment across {3 * n_per_world} trunks & saving safetensors...", flush=True)
    models_by_domain = {"pendulum": p_models, "lorenz": l_models, "modular": m_models}
    ids_by_domain = {"pendulum": p_ids, "lorenz": l_ids, "modular": m_ids}
    meta_by_domain = {"pendulum": p_meta_list, "lorenz": l_meta_list, "modular": m_meta_list}
    records_by_domain = {"pendulum": p_records, "lorenz": l_records, "modular": m_records}

    align_report = align_canonical_trunk_corpus(
        models_by_domain,
        anchor_domain="pendulum",
        max_iters=15,
        probe_seed=9100,
        model_ids_by_domain=ids_by_domain,
    )
    align_dict = align_report.to_dict()
    print(
        f"  Aligned {align_report.n_total_models} trunks: max_fwd_diff={align_report.max_forward_discrepancy:.3e}, "
        f"within_L2: {align_dict['before']['combined_within_l2']['mean']:.2f} -> "
        f"{align_dict['after']['combined_within_l2']['mean']:.2f}, "
        f"between_L2: {align_dict['before']['combined_between_l2']['mean']:.2f} -> "
        f"{align_dict['after']['combined_between_l2']['mean']:.2f}",
        flush=True,
    )

    ordered_entries: list[tuple[str, str, int, CanonicalTrunkModel, dict[str, Any], dict[str, Any]]] = []
    for dname in WORLD_NAMES:
        for idx, (bid, mod, mmeta, rec) in enumerate(
            zip(ids_by_domain[dname], models_by_domain[dname], meta_by_domain[dname], records_by_domain[dname])
        ):
            ordered_entries.append((dname, bid, idx, mod, mmeta, rec))

    aligned_trunk_weights = np.stack(
        [entry[3].pack_trunk_weights() for entry in ordered_entries],
        axis=0,
    ).astype(np.float32)
    corpus_weight_l2s = np.linalg.norm(aligned_trunk_weights.astype(np.float64), axis=1)
    all_corpus_mean_l2 = float(np.mean(corpus_weight_l2s))
    per_domain_weight_l2 = {
        "pendulum": _scalar_summary(corpus_weight_l2s[0:n_per_world].tolist()),
        "lorenz": _scalar_summary(corpus_weight_l2s[n_per_world : 2 * n_per_world].tolist()),
        "modular": _scalar_summary(corpus_weight_l2s[2 * n_per_world : 3 * n_per_world].tolist()),
        "all": _scalar_summary(corpus_weight_l2s.tolist()),
    }
    own_corpus_mean_l2 = {
        dname: float(per_domain_weight_l2[dname]["mean"]) for dname in WORLD_NAMES
    }

    # Attach corpus L2 ratios to oracle runs now that corpus means are known.
    for wname, o_runs in (
        ("pendulum", p_oracle_runs),
        ("lorenz", l_oracle_runs),
        ("modular", m_oracle_runs),
    ):
        for r in o_runs:
            wn = float(r["weight_l2_norm"])
            r["weight_l2_ratio_to_own_corpus_mean"] = float(wn / max(own_corpus_mean_l2[wname], _EPS))
            r["weight_l2_ratio_to_all_corpus_mean"] = float(wn / max(all_corpus_mean_l2, _EPS))

    # Persist each aligned trunk to corpus/<body_id>.safetensors + corpus_manifest.json
    manifest_entries: list[dict[str, Any]] = []
    for row_idx, (dname, bid, local_idx, mod, mmeta, rec) in enumerate(ordered_entries):
        sf_name = f"{bid}.safetensors"
        sf_path = corpus_dir / sf_name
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
        manifest_entries.append(
            {
                "row_index": row_idx,
                "body_id": bid,
                "domain": dname,
                "local_index": local_idx,
                "world_id": mmeta["world_id"],
                "parameter_name": mmeta["parameter_name"],
                "parameter_value": mmeta["parameter_value"],
                "seed": mmeta["seed"],
                "safetensors_file": sf_name,
                "aligned_trunk_l2": float(corpus_weight_l2s[row_idx]),
                "adapter_frozen_verified": bool(rec["training"]["adapter_frozen_verified"]),
                "eval_summary": rec["eval"],
            }
        )

    manifest_path = corpus_dir / "corpus_manifest.json"
    manifest_payload = {
        "schema_version": "exp09_corpus_manifest_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": cfg["mode"],
        "anchor_domain": "pendulum",
        "trunk_config": TRUNK_CFG.to_dict(),
        "trunk_param_count": trunk_param_count,
        "n_total_models": len(manifest_entries),
        "max_forward_discrepancy": float(align_report.max_forward_discrepancy),
        "entries": manifest_entries,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # [4/6] SVD Reconstruction Ceiling
    # ------------------------------------------------------------------
    svd_dims: tuple[int, ...] = tuple(cfg["svd_latent_dims"])
    print(f"[4/6] Evaluating SVD reconstruction ceiling at latent_dims={svd_dims}...", flush=True)
    svd_raw = evaluate_svd_reconstruction_ceiling(aligned_trunk_weights, svd_dims)

    def _eval_corpus_weight_matrix(weight_mat: np.ndarray, tag: str) -> dict[str, Any]:
        p_evs, l_evs, m_evs = [], [], []
        for row_idx, (dname, bid, _, tmpl, mmeta, _) in enumerate(ordered_entries):
            recon_m = _clone_model_with_trunk_weights(tmpl, weight_mat[row_idx])
            if dname == "pendulum":
                sp = p_splits[float(mmeta["parameter_value"])]
                p_evs.append(
                    _evaluate_continuous_model(
                        recon_m,
                        f"{bid}_{tag}",
                        sp["probe_v"],
                        sp["probe_y"],
                        sp["eval_v"],
                        sp["eval_y"],
                        sp["eval_gt"],
                        ref_ghost_chart=None,
                        k=CONT_K,
                        metric=METRIC,
                        n_perm_eval=int(cfg["n_perm_eval"]),
                        seed=41000 + row_idx * 13,
                    )
                )
            elif dname == "lorenz":
                sp = l_splits[float(mmeta["parameter_value"])]
                l_evs.append(
                    _evaluate_continuous_model(
                        recon_m,
                        f"{bid}_{tag}",
                        sp["probe_v"],
                        sp["probe_y"],
                        sp["eval_v"],
                        sp["eval_y"],
                        sp["eval_gt"],
                        ref_ghost_chart=None,
                        k=CONT_K,
                        metric=METRIC,
                        n_perm_eval=int(cfg["n_perm_eval"]),
                        seed=42000 + row_idx * 13,
                    )
                )
            else:
                m_evs.append(
                    _evaluate_modular_model(
                        recon_m,
                        f"{bid}_{tag}",
                        m_split["probe_views"]["onehot"],
                        m_split["probe_y"],
                        m_split["eval_views"]["onehot"],
                        m_split["eval_y"],
                        m_split["geo_views"]["onehot"],
                        m_split["geo_y"],
                        m_split["geo_gt_s1"],
                        m_split["geo_gt_t2"],
                        ref_ghost_chart=m_ref_ghost_chart,
                        p=MODULAR_P,
                        k_geo=MODULAR_K_GEO,
                        k_ghost=MODULAR_GHOST_K,
                        metric=METRIC,
                        n_perm_geo=int(cfg["n_perm_eval"]),
                        seed=43000 + row_idx * 13,
                    )
                )
        return {
            "pendulum": {
                "holdout_r2": _scalar_summary([float(e["holdout_r2"]) for e in p_evs if e["finite"]]),
                "frozen_probe_r2": _scalar_summary([float(e["frozen_probe_r2"]) for e in p_evs if e["finite"]]),
                "gt_cal": _scalar_summary([float(e["gt_cal"]) for e in p_evs if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in p_evs if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in p_evs if e["finite"]]),
            },
            "lorenz": {
                "holdout_r2": _scalar_summary([float(e["holdout_r2"]) for e in l_evs if e["finite"]]),
                "frozen_probe_r2": _scalar_summary([float(e["frozen_probe_r2"]) for e in l_evs if e["finite"]]),
                "gt_cal": _scalar_summary([float(e["gt_cal"]) for e in l_evs if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in l_evs if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in l_evs if e["finite"]]),
            },
            "modular": {
                "val_acc": _scalar_summary([float(e["val_acc"]) for e in m_evs if e["finite"]]),
                "frozen_probe_accuracy": _scalar_summary([float(e["frozen_probe_accuracy"]) for e in m_evs if e["finite"]]),
                "ref_ghost_calibrated_alignment": _scalar_summary([float(e["ref_ghost_calibrated_alignment"]) for e in m_evs if e["finite"] and e["ref_ghost_calibrated_alignment"] is not None]),
                "gt_s1_cal": _scalar_summary([float(e["gt_s1_cal"]) for e in m_evs if e["finite"]]),
                "fourier_top5": _scalar_summary([float(e["fourier"]["top5_energy_ratio"]) for e in m_evs if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in m_evs if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in m_evs if e["finite"]]),
            },
        }

    svd_ceiling_out: dict[str, Any] = {
        "full_aligned_baseline": _eval_corpus_weight_matrix(aligned_trunk_weights, "full_aligned"),
        "by_latent_dim": {},
    }
    for d in svd_dims:
        entry = svd_raw[d]
        dom_metrics = _eval_corpus_weight_matrix(entry["reconstructed_weights"], f"svd_d{d}")
        svd_ceiling_out["by_latent_dim"][str(d)] = {
            "requested_latent_dim": int(entry["requested_latent_dim"]),
            "effective_latent_dim": int(entry["effective_latent_dim"]),
            "explained_variance_ratio": float(entry["explained_variance_ratio"]),
            "mean_rel_l2_error": float(entry["mean_rel_l2_error"]),
            "max_rel_l2_error": float(entry["max_rel_l2_error"]),
            "domains": dom_metrics,
        }
        print(
            f"  SVD d={d}: exp_var={entry['explained_variance_ratio']:.4f}, "
            f"mean_rel={entry['mean_rel_l2_error']:.4f} | "
            f"P_probe_R2={dom_metrics['pendulum']['frozen_probe_r2']['mean']:.4f}, "
            f"L_probe_R2={dom_metrics['lorenz']['frozen_probe_r2']['mean']:.4f}, "
            f"M_probe_acc={dom_metrics['modular']['frozen_probe_accuracy']['mean']:.4f}, "
            f"M_F5={dom_metrics['modular']['fourier_top5']['mean']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # [5/6] Fit Unified ConditionalWeightDiffusion (Main ON + OFAT OFF)
    # ------------------------------------------------------------------
    corpus_ghosts = [*p_ghosts_ordered, *l_ghosts_ordered, *m_ghosts]
    test_ghosts = {
        "pendulum": p_test_ghost,
        "lorenz": l_test_ghost,
        "modular": m_test_ghost,
    }
    rewired_deg_ghosts = {
        d: make_rewired_null_ghost(g, seed=610000 + idx, mode="degree_preserving")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }
    rewired_er_ghosts = {
        d: make_rewired_null_ghost(g, seed=620000 + idx, mode="erdos_renyi")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }

    cond_cfg = GhostConditionConfig()
    main_wd_cfg = WeightDiffusionConfig(
        latent_dim=int(cfg["wd_latent_dim"]),
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=int(cfg["wd_diffusion_steps"]),
        epochs=int(cfg["wd_epochs"]),
        batch_size=int(cfg["wd_batch_size"]),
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
    print(
        f"[5/6] Fitting unified ConditionalWeightDiffusion (main: d={main_wd_cfg.latent_dim}, "
        f"epochs={main_wd_cfg.epochs}, ood_decay=1.5) & OFAT control (ood_decay=None)...",
        flush=True,
    )
    diffusion_main = ConditionalWeightDiffusion(main_wd_cfg)
    t0_main = time.perf_counter()
    main_train_res = diffusion_main.fit(aligned_trunk_weights, corpus_ghosts)
    main_train_elapsed = float(time.perf_counter() - t0_main)
    if diffusion_main._conditioner.feature_dim != EXPECTED_COND_DIM:
        raise RuntimeError(
            f"Expected conditioner feature_dim={EXPECTED_COND_DIM}, "
            f"got {diffusion_main._conditioner.feature_dim}."
        )

    wd_ckpt_path = output_dir / "weight_diffusion_model.safetensors"
    diffusion_main.save(wd_ckpt_path)
    reloaded_main = ConditionalWeightDiffusion.load(wd_ckpt_path)
    roundtrip_per_world: dict[str, float] = {}
    roundtrip_max_diff = 0.0
    for wname in WORLD_NAMES:
        w_orig = diffusion_main.sample_weights(test_ghosts[wname], seed=95000)
        w_rel = reloaded_main.sample_weights(test_ghosts[wname], seed=95000)
        diff = float(np.max(np.abs(w_orig - w_rel)))
        roundtrip_per_world[wname] = diff
        roundtrip_max_diff = max(roundtrip_max_diff, diff)
    roundtrip_verified = bool(
        reloaded_main.config == main_wd_cfg and roundtrip_max_diff <= 1e-6
    )
    print(
        f"  Main WD saved to {wd_ckpt_path} | roundtrip_verified={roundtrip_verified} "
        f"(max_abs_diff={roundtrip_max_diff:.3e}) | loss: {main_train_res.initial_loss:.4f} -> "
        f"{main_train_res.final_loss:.4f} ({main_train_elapsed:.1f}s)",
        flush=True,
    )

    ofat_wd_cfg = WeightDiffusionConfig(
        latent_dim=int(cfg["wd_latent_dim"]),
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=int(cfg["wd_diffusion_steps"]),
        epochs=int(cfg["wd_epochs"]),
        batch_size=int(cfg["wd_batch_size"]),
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
    diffusion_ofat_off = ConditionalWeightDiffusion(ofat_wd_cfg)
    t0_off = time.perf_counter()
    ofat_train_res = diffusion_ofat_off.fit(aligned_trunk_weights, corpus_ghosts)
    ofat_train_elapsed = float(time.perf_counter() - t0_off)
    print(
        f"  OFAT OFF WD fitted | loss: {ofat_train_res.initial_loss:.4f} -> "
        f"{ofat_train_res.final_loss:.4f} ({ofat_train_elapsed:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [6/6] Zero-Gradient Causal Evaluation (6 Conditions + OFAT OFF + PCA/SVD Viz)
    # ------------------------------------------------------------------
    print("[6/6] Evaluating 3 worlds x 6 conditions (main ON) & OFAT ablation (OFF)...", flush=True)
    sample_seeds: tuple[int, ...] = tuple(int(s) for s in cfg["sample_seeds"])
    eval_ctx = {
        "pendulum": {
            "probe_v": p_test_sp["probe_v"],
            "probe_y": p_test_sp["probe_y"],
            "eval_v": p_test_sp["eval_v"],
            "eval_y": p_test_sp["eval_y"],
            "eval_gt": p_test_sp["eval_gt"],
            "ref_ghost_chart": p_ref_ghost_chart,
        },
        "lorenz": {
            "probe_v": l_test_sp["probe_v"],
            "probe_y": l_test_sp["probe_y"],
            "eval_v": l_test_sp["eval_v"],
            "eval_y": l_test_sp["eval_y"],
            "eval_gt": l_test_sp["eval_gt"],
            "ref_ghost_chart": l_ref_ghost_chart,
        },
        "modular": {
            "probe_v": m_split["probe_views"]["onehot"],
            "probe_y": m_split["probe_y"],
            "eval_v": m_split["eval_views"]["onehot"],
            "eval_y": m_split["eval_y"],
            "geo_v": m_split["geo_views"]["onehot"],
            "geo_y": m_split["geo_y"],
            "geo_gt_s1": m_split["geo_gt_s1"],
            "geo_gt_t2": m_split["geo_gt_t2"],
            "ref_ghost_chart": m_ref_ghost_chart,
        },
    }
    templates_by_world = {
        "pendulum": models_by_domain["pendulum"][0],
        "lorenz": models_by_domain["lorenz"][0],
        "modular": models_by_domain["modular"][0],
    }

    # Build random_init baselines once (shared across reports)
    random_init_runs_by_world: dict[str, list[dict[str, Any]]] = {}
    for wname in WORLD_NAMES:
        tmpl = templates_by_world[wname]
        r_runs: list[dict[str, Any]] = []
        for s_val in sample_seeds:
            rm = _build_random_init_model(tmpl, seed=92000 + s_val)
            wn = float(np.linalg.norm(rm.pack_trunk_weights().astype(np.float64)))
            if wname in ("pendulum", "lorenz"):
                ctx = eval_ctx[wname]
                ev = _evaluate_continuous_model(
                    rm,
                    f"rand_{wname}_s{s_val}",
                    ctx["probe_v"],
                    ctx["probe_y"],
                    ctx["eval_v"],
                    ctx["eval_y"],
                    ctx["eval_gt"],
                    ref_ghost_chart=ctx["ref_ghost_chart"],
                    k=CONT_K,
                    metric=METRIC,
                    n_perm_eval=int(cfg["n_perm_eval"]),
                    seed=(71000 if wname == "pendulum" else 72000) + s_val * 19,
                )
            else:
                ctx = eval_ctx["modular"]
                ev = _evaluate_modular_model(
                    rm,
                    f"rand_{wname}_s{s_val}",
                    ctx["probe_v"],
                    ctx["probe_y"],
                    ctx["eval_v"],
                    ctx["eval_y"],
                    ctx["geo_v"],
                    ctx["geo_y"],
                    ctx["geo_gt_s1"],
                    ctx["geo_gt_t2"],
                    ref_ghost_chart=ctx["ref_ghost_chart"],
                    p=MODULAR_P,
                    k_geo=MODULAR_K_GEO,
                    k_ghost=MODULAR_GHOST_K,
                    metric=METRIC,
                    n_perm_geo=int(cfg["n_perm_eval"]),
                    seed=73000 + s_val * 19,
                )
            r_runs.append(
                {
                    "sample_seed": int(s_val),
                    "isfinite": bool(ev["finite"]),
                    "ood_diagnostics": None,
                    "weight_l2_norm": wn,
                    "weight_l2_ratio_to_own_corpus_mean": float(
                        wn / max(own_corpus_mean_l2[wname], _EPS)
                    ),
                    "weight_l2_ratio_to_all_corpus_mean": float(
                        wn / max(all_corpus_mean_l2, _EPS)
                    ),
                    "eval": ev,
                }
            )
        random_init_runs_by_world[wname] = r_runs

    oracle_runs_by_world = {
        "pendulum": p_oracle_runs,
        "lorenz": l_oracle_runs,
        "modular": m_oracle_runs,
    }

    main_causal_eval, main_generated_records = _evaluate_wd_model_across_worlds(
        diffusion=diffusion_main,
        conditions_to_eval=EVAL_CONDITIONS_ORDER,
        sample_seeds=sample_seeds,
        test_ghosts=test_ghosts,
        rewired_deg_ghosts=rewired_deg_ghosts,
        rewired_er_ghosts=rewired_er_ghosts,
        templates_by_world=templates_by_world,
        eval_ctx=eval_ctx,
        own_corpus_mean_l2=own_corpus_mean_l2,
        all_corpus_mean_l2=all_corpus_mean_l2,
        n_perm_eval=int(cfg["n_perm_eval"]),
        random_init_runs_by_world=random_init_runs_by_world,
        oracle_runs_by_world=oracle_runs_by_world,
        collect_generated_weights=True,
    )

    ofat_causal_eval, _ = _evaluate_wd_model_across_worlds(
        diffusion=diffusion_ofat_off,
        conditions_to_eval=WD_CONDITIONS_ORDER,
        sample_seeds=sample_seeds,
        test_ghosts=test_ghosts,
        rewired_deg_ghosts=rewired_deg_ghosts,
        rewired_er_ghosts=rewired_er_ghosts,
        templates_by_world=templates_by_world,
        eval_ctx=eval_ctx,
        own_corpus_mean_l2=own_corpus_mean_l2,
        all_corpus_mean_l2=all_corpus_mean_l2,
        n_perm_eval=int(cfg["n_perm_eval"]),
        collect_generated_weights=False,
    )

    ofat_comparison: dict[str, Any] = {}
    for wname in WORLD_NAMES:
        pk = _primary_probe_key(wname)
        gk = _primary_gt_key(wname)
        w_cmp: dict[str, Any] = {}
        for cname in WD_CONDITIONS_ORDER:
            g_on = main_causal_eval[wname]["conditions"][cname]
            g_off = ofat_causal_eval[wname]["conditions"][cname]
            p_on, p_off = _metric_mean(g_on, pk), _metric_mean(g_off, pk)
            rg_on, rg_off = (
                _metric_mean(g_on, "ref_ghost_calibrated_alignment"),
                _metric_mean(g_off, "ref_ghost_calibrated_alignment"),
            )
            gt_on, gt_off = _metric_mean(g_on, gk), _metric_mean(g_off, gk)
            r_on, r_off = (
                _metric_mean(g_on, "weight_l2_ratio_to_own_corpus_mean"),
                _metric_mean(g_off, "weight_l2_ratio_to_own_corpus_mean"),
            )
            w_cmp[cname] = {
                "probe_metric": pk,
                "probe_on": p_on,
                "probe_off": p_off,
                "probe_delta_on_minus_off": (p_on - p_off) if (p_on is not None and p_off is not None) else None,
                "ref_ghost_on": rg_on,
                "ref_ghost_off": rg_off,
                "ref_ghost_delta_on_minus_off": (rg_on - rg_off) if (rg_on is not None and rg_off is not None) else None,
                "gt_metric": gk,
                "gt_on": gt_on,
                "gt_off": gt_off,
                "l2_ratio_own_on": r_on,
                "l2_ratio_own_off": r_off,
                "ood_gate_on": g_on["ood_diagnostics"]["ood_gate"],
                "ood_gate_off": g_off["ood_diagnostics"]["ood_gate"],
                "raw_rms_norm": g_on["ood_diagnostics"]["raw_rms_norm"],
            }
        ofat_comparison[wname] = w_cmp

    # Print concise evaluation table
    for wname in WORLD_NAMES:
        pk = _primary_probe_key(wname)
        gk = _primary_gt_key(wname)
        for cname in EVAL_CONDITIONS_ORDER:
            g = main_causal_eval[wname]["conditions"][cname]
            ratio_own = _metric_mean(g, "weight_l2_ratio_to_own_corpus_mean")
            pv = _metric_mean(g, pk)
            rg = _metric_mean(g, "ref_ghost_calibrated_alignment")
            gv = _metric_mean(g, gk)
            ood_g = g["ood_diagnostics"]["ood_gate"] if g["ood_diagnostics"] else None
            ood_str = f"{ood_g:.4f}" if ood_g is not None else "N/A"
            print(
                f"  MAIN[{wname}/{cname:17s}]: ok={g['n_ok']}/{g['n_seeds']}, gate={ood_str}, "
                f"L2r={ratio_own:.2f}x, {pk}={pv:.4f}, ref_ghost={rg:.4f}, {gk}={gv:.4f}, "
                f"collapsed={g['any_collapsed']}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Visualization payloads (Batch R1-C)
    # ------------------------------------------------------------------
    corpus_cond_mat = diffusion_main._conditioner.transform_batch(corpus_ghosts).astype(np.float64)
    cond_pca_fit = compute_pca_2d(corpus_cond_mat)
    corpus_cond_ood = [diffusion_main.compute_condition_ood_diagnostics(g) for g in corpus_ghosts]
    cond_corpus_points = [
        {
            "body_id": entry[1],
            "domain": entry[0],
            "parameter_value": entry[4]["parameter_value"],
            "x": float(cond_pca_fit["coords"][row_idx, 0]),
            "y": float(cond_pca_fit["coords"][row_idx, 1]),
            "raw_rms_norm": float(corpus_cond_ood[row_idx]["raw_rms_norm"]),
            "ood_gate": float(corpus_cond_ood[row_idx]["ood_gate"]),
        }
        for row_idx, entry in enumerate(ordered_entries)
    ]
    cond_eval_points: list[dict[str, Any]] = []
    for wname in WORLD_NAMES:
        for cname, g_obj in (
            ("matched", test_ghosts[wname]),
            ("rewired_deg", rewired_deg_ghosts[wname]),
            ("rewired_er", rewired_er_ghosts[wname]),
        ):
            vec = diffusion_main._conditioner.transform(g_obj).astype(np.float64)[None, :]
            proj = compute_pca_2d(
                vec, mean=cond_pca_fit["mean"], components=cond_pca_fit["components"]
            )["coords"][0]
            ood_d = diffusion_main.compute_condition_ood_diagnostics(g_obj)
            cond_eval_points.append(
                {
                    "world": wname,
                    "condition": cname,
                    "label": f"{wname}_{cname}",
                    "x": float(proj[0]),
                    "y": float(proj[1]),
                    "raw_rms_norm": float(ood_d["raw_rms_norm"]),
                    "ood_gate": float(ood_d["ood_gate"]),
                }
            )

    weight_svd_fit = compute_pca_2d(aligned_trunk_weights.astype(np.float64))
    weight_corpus_points = [
        {
            "body_id": entry[1],
            "domain": entry[0],
            "parameter_value": entry[4]["parameter_value"],
            "x": float(weight_svd_fit["coords"][row_idx, 0]),
            "y": float(weight_svd_fit["coords"][row_idx, 1]),
            "weight_l2_norm": float(corpus_weight_l2s[row_idx]),
        }
        for row_idx, entry in enumerate(ordered_entries)
    ]
    weight_gen_points: list[dict[str, Any]] = []
    for rec in main_generated_records:
        proj = compute_pca_2d(
            rec["weight_vector"][None, :],
            mean=weight_svd_fit["mean"],
            components=weight_svd_fit["components"],
        )["coords"][0]
        weight_gen_points.append(
            {
                "world": rec["world"],
                "condition": rec["condition"],
                "sample_seed": int(rec["sample_seed"]),
                "x": float(proj[0]),
                "y": float(proj[1]),
                "weight_l2_norm": float(rec["weight_l2_norm"]),
            }
        )

    go_pivot = evaluate_go_pivot_gates(
        main_causal_eval,
        roundtrip_verified=roundtrip_verified,
        all_adapters_frozen=all_adapters_frozen_verified,
    )
    print(
        f"  => go_pivot_evaluation: {go_pivot['verdict']} "
        f"(passed={len(go_pivot['passed_gates'])}, failed={go_pivot['failed_gates']})",
        flush=True,
    )

    total_elapsed = float(time.perf_counter() - t_start)
    payload: dict[str, Any] = {
        "schema_version": "exp09_unified_3world_wd_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": cfg["mode"],
        "total_elapsed_sec": total_elapsed,
        "run_settings": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()
        },
        "trunk_spec": {
            "trunk_config": TRUNK_CFG.to_dict(),
            "trunk_param_count": trunk_param_count,
            "continuous_adapter": {
                "domains": ["pendulum", "lorenz"],
                "adapter_seed": ADAPTER_SEED_CONTINUOUS_3D,
                "use_input_norm": True,
                "head_output_dim": 3,
                "task_type": "regression",
                "use_target_norm": True,
            },
            "modular_adapter": {
                "domains": ["modular"],
                "adapter_seed": ADAPTER_SEED_MODULAR,
                "use_input_norm": False,
                "head_output_dim": MODULAR_P,
                "task_type": "classification",
                "use_target_norm": False,
            },
            "all_adapters_frozen_verified": all_adapters_frozen_verified,
            "all_corpus_adapters_frozen_verified": all_corpus_adapters_frozen,
            "all_oracle_adapters_frozen_verified": all(oracle_models_adapter_ok),
        },
        "modular_label_smoothing_precheck": MODULAR_PRECHECK_SUMMARY,
        "data_splits": {
            "pendulum": {
                "corpus_lengths": list(p_lengths),
                "unseen_test_length": p_test_L,
                "n_seeds_per_param": n_cont_seeds,
                "horizon_steps": 1,
                "n_train": int(cfg["cont_n_train"]),
                "n_probe_train": int(cfg["cont_n_probe"]),
                "n_eval": int(cfg["cont_n_eval"]),
                "k": CONT_K,
                "metric": METRIC,
            },
            "lorenz": {
                "corpus_rhos": list(l_rhos),
                "unseen_test_rho": l_test_rho,
                "n_seeds_per_param": n_cont_seeds,
                "horizon_steps": 5,
                "n_train": int(cfg["cont_n_train"]),
                "n_probe_train": int(cfg["cont_n_probe"]),
                "n_eval": int(cfg["cont_n_eval"]),
                "k": CONT_K,
                "metric": METRIC,
            },
            "modular": {
                "world_id": m_world.world_id,
                "p": MODULAR_P,
                "operation": "add",
                "train_fraction": MODULAR_TRAIN_FRACTION,
                "n_train": int(m_split["train_anchors"].n_anchors),
                "n_probe_train": int(m_split["probe_anchors"].n_anchors),
                "probe_train_unique_classes": int(m_split["probe_train_unique_classes"]),
                "n_eval": int(m_split["eval_anchors"].n_anchors),
                "n_holdout_geo": int(m_split["geo_anchors"].n_anchors),
                "k_geo": MODULAR_K_GEO,
                "n_ghost_pool": int(m_split["ghost_pool_anchors"].n_anchors),
                "ghost_n": MODULAR_GHOST_N,
                "ghost_k": MODULAR_GHOST_K,
                "n_corpus_models": n_per_world,
                "disjoint_anchor_sets_verified": True,
                "test_vs_corpus_ghost_anchor_overlap": m_test_overlap_stats,
            },
        },
        "corpus_training": {
            "pendulum": {
                "models": p_records,
                "summary": {
                    "holdout_r2": _scalar_summary([float(r["eval"]["holdout_r2"]) for r in p_records]),
                    "frozen_probe_r2": _scalar_summary([float(r["eval"]["frozen_probe_r2"]) for r in p_records]),
                    "gt_cal": _scalar_summary([float(r["eval"]["gt_cal"]) for r in p_records]),
                    "final_trunk_weight_l2": _scalar_summary([float(r["training"]["final_trunk_weight_l2"]) for r in p_records]),
                    "initial_trunk_weight_l2": _scalar_summary([float(r["training"]["initial_trunk_weight_l2"]) for r in p_records]),
                },
            },
            "lorenz": {
                "models": l_records,
                "summary": {
                    "holdout_r2": _scalar_summary([float(r["eval"]["holdout_r2"]) for r in l_records]),
                    "frozen_probe_r2": _scalar_summary([float(r["eval"]["frozen_probe_r2"]) for r in l_records]),
                    "gt_cal": _scalar_summary([float(r["eval"]["gt_cal"]) for r in l_records]),
                    "final_trunk_weight_l2": _scalar_summary([float(r["training"]["final_trunk_weight_l2"]) for r in l_records]),
                    "initial_trunk_weight_l2": _scalar_summary([float(r["training"]["initial_trunk_weight_l2"]) for r in l_records]),
                },
            },
            "modular": {
                "models": m_records,
                "summary": {
                    "val_acc": _scalar_summary([float(r["eval"]["val_acc"]) for r in m_records]),
                    "peak_val_acc": _scalar_summary([float(r["training"]["peak_val_acc"]) for r in m_records]),
                    "frozen_probe_accuracy": _scalar_summary([float(r["eval"]["frozen_probe_accuracy"]) for r in m_records]),
                    "ref_ghost_calibrated_alignment": _scalar_summary([float(r["eval"]["ref_ghost_calibrated_alignment"]) for r in m_records]),
                    "gt_s1_cal": _scalar_summary([float(r["eval"]["gt_s1_cal"]) for r in m_records]),
                    "fourier_top5": _scalar_summary([float(r["eval"]["fourier"]["top5_energy_ratio"]) for r in m_records]),
                    "final_trunk_weight_l2": _scalar_summary([float(r["training"]["final_trunk_weight_l2"]) for r in m_records]),
                    "initial_trunk_weight_l2": _scalar_summary([float(r["training"]["initial_trunk_weight_l2"]) for r in m_records]),
                    "time_to_grokking_90_values": [r["training"]["time_to_grokking_90"] for r in m_records],
                    "min_post_t90_val_acc_values": [r["training"]["min_post_t90_val_acc"] for r in m_records],
                    "n_grokked_90": sum(1 for r in m_records if r["training"]["time_to_grokking_90"] is not None),
                    "n_val_acc_ge_0p98": sum(1 for r in m_records if float(r["eval"]["val_acc"]) >= 0.98),
                },
            },
        },
        "alignment": {
            **align_dict,
            "aligned_trunk_weight_l2_by_domain": per_domain_weight_l2,
            "corpus_safetensors_dir": str(corpus_dir),
            "corpus_manifest_path": str(manifest_path),
            "n_saved_trunks": len(manifest_entries),
        },
        "svd_reconstruction_ceiling": svd_ceiling_out,
        "lobo_ghosts": {
            "pendulum": p_lobo_diag,
            "lorenz": l_lobo_diag,
            "modular": {
                "world_id": m_world.world_id,
                "lobo_excluded": ["onehot", "CanonicalTrunk"],
                "teachers": m_teacher_info,
                "n_ghost": MODULAR_GHOST_N,
                "k_ghost": MODULAR_GHOST_K,
                "corpus_ghosts_topology": m_corpus_ghost_topos,
                "test_ghost_topology": m_test_ghost_topo,
                "ref_eval_ghost_topology": m_ref_eval_ghost_topo,
                "test_rewired_deg_topology": _ghost_topology_summary(
                    rewired_deg_ghosts["modular"],
                    k=MODULAR_GHOST_K,
                    targets=m_query_targets[f"g_{m_test_ghost_seed}"],
                    p=MODULAR_P,
                ),
                "test_rewired_er_topology": _ghost_topology_summary(
                    rewired_er_ghosts["modular"],
                    k=MODULAR_GHOST_K,
                    targets=m_query_targets[f"g_{m_test_ghost_seed}"],
                    p=MODULAR_P,
                ),
            },
        },
        "weight_diffusion": {
            "config": main_wd_cfg.to_dict(),
            "model_safetensors_path": str(wd_ckpt_path),
            "checkpoint_roundtrip_verified": roundtrip_verified,
            "checkpoint_roundtrip_max_abs_diff": roundtrip_max_diff,
            "checkpoint_roundtrip_per_world": roundtrip_per_world,
            "conditioner_feature_dim": int(diffusion_main._conditioner.feature_dim),
            "train_elapsed_sec": main_train_elapsed,
            "train_result": main_train_res.to_dict(),
            "corpus_ood_diagnostics_summary": {
                "raw_rms_norm": _scalar_summary([float(d["raw_rms_norm"]) for d in corpus_cond_ood]),
                "raw_max_abs_z": _scalar_summary([float(d["raw_max_abs_z"]) for d in corpus_cond_ood]),
                "ood_gate": _scalar_summary([float(d["ood_gate"]) for d in corpus_cond_ood]),
                "n_attenuated": sum(1 for d in corpus_cond_ood if bool(d["is_ood_attenuated"])),
            },
            "oracle_note": (
                "Pendulum/Lorenz supervised_oracle models are trained on unseen interpolation targets "
                "(L=1.5, rho=32.0) and never used in alignment/corpus/WD training. Modular oracle models "
                "use independent trunk seeds on the same train split as an upper-bound reference."
            ),
            "causal_evaluation": main_causal_eval,
        },
        "ofat_ood_decay_ablation": {
            "config": ofat_wd_cfg.to_dict(),
            "train_elapsed_sec": ofat_train_elapsed,
            "train_result": ofat_train_res.to_dict(),
            "causal_evaluation": ofat_causal_eval,
            "comparison_on_vs_off": ofat_comparison,
        },
        "visualization_data": {
            "condition_space_pca_2d": {
                "explained_variance_ratio": cond_pca_fit["explained_variance_ratio"],
                "cumulative_2d": cond_pca_fit["cumulative_2d"],
                "corpus_points": cond_corpus_points,
                "eval_points": cond_eval_points,
            },
            "weight_space_svd_2d": {
                "explained_variance_ratio": weight_svd_fit["explained_variance_ratio"],
                "cumulative_2d": weight_svd_fit["cumulative_2d"],
                "corpus_points": weight_corpus_points,
                "generated_points": weight_gen_points,
            },
        },
        "go_pivot_evaluation": go_pivot,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved summary to {summary_path} (total={total_elapsed:.1f}s)", flush=True)
    rendered = render_all_unified_3world_wd_artifacts(payload, output_dir)
    print(f"Rendered {len(rendered)} visualization artifacts in {output_dir}", flush=True)
    return payload


def render_only_from_summary(output_dir: Path) -> dict[str, Path]:
    """Read existing ``<output_dir>/summary.json`` read-only and render 4 PNGs + report.html."""
    summary_path = Path(output_dir) / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Existing summary.json not found for --render-only: {summary_path}")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    rendered = render_all_unified_3world_wd_artifacts(payload, Path(output_dir))
    for name, path in rendered.items():
        print(f"Rendered {name}: {path}", flush=True)
    return rendered


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Batch R1-B unified 3-world ConditionalWeightDiffusion experiment (exp09)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp09_unified_3world_wd"),
        help="Output directory for summary.json, weight_diffusion_model.safetensors, and corpus/.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast 18-model (6/6/6) smoke configuration instead of the full 36-model corpus.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Read existing <output-dir>/summary.json without modifying it and render 4 PNGs + report.html.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_args()
    if bool(cli_args.render_only):
        render_only_from_summary(output_dir=cli_args.output_dir)
    else:
        run_experiment(output_dir=cli_args.output_dir, quick=bool(cli_args.quick))
