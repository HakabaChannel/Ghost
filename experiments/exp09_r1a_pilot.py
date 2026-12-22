"""Batch R1-A: Canonical 3-World Trunk Feasibility Pilot Diagnostics.

Diagnoses four scientific risks across Pendulum, Lorenz, and Modular Z_59 on real
data BEFORE building the full exp09_unified_3world_wd experiment:
1. Supervised convergence of CanonicalTrunkModel with frozen semi-orthogonal
   InputAdapter across all 3 worlds (including bit-identical adapter freeze check).
2. Two-stage exact Hungarian alignment across 9 heterogeneous CanonicalTrunkModels
   (3 worlds x 3 seeds), verifying forward-pass preservation and L2/SVD stats.
3. Truncated-SVD reconstruction ceiling at latent_dim in (4, 6, 8) evaluated with
   frozen probes and ground-truth k-NN calibrated alignment.
4. Default 75-dim GhostConditioner scaling (max_abs_cond_z) and lightweight
   ConditionalWeightDiffusion sampling stability under matched, swapped,
   rewired_deg, and rewired_er controls (WITHOUT modifying weight_diffusion.py).

Usage:
    python experiments/exp09_r1a_pilot.py
    python experiments/exp09_r1a_pilot.py --output-dir artifacts/exp09_unified_3world_wd
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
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
    GhostConditioner,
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
)
from ghost.worlds.lorenz import LorenzWorld
from ghost.worlds.lorenz.physics import LorenzParams
from ghost.worlds.modular import ModularArithWorld
from ghost.worlds.pendulum import PendulumWorld
from ghost.worlds.pendulum.physics import PendulumParams

_EPS = 1e-12
_TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
_MODULAR_REF_TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(128, 64),
    latent_dim=32,
    activation="gelu",
)
_ADAPTER_SEED_CONTINUOUS_3D = 1001
_ADAPTER_SEED_MODULAR = 1002
_MODULAR_P = 59
_MODULAR_TRAIN_FRACTION = 0.4
_MODULAR_N_PROBE_TRAIN = 489
_MODULAR_N_EVAL = 400
_MODULAR_N_GEO = 240
_MODULAR_K_GEO = 15
_MODULAR_GHOST_N = 240
_MODULAR_GHOST_K = 15
_CONT_K = 10
_CONT_GHOST_N = 160
_METRIC = "cosine"
_EXPECTED_COND_DIM = 75
_EXPECTED_TRUNK_PARAMS = 14496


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


def _evaluate_continuous_model(
    model: CanonicalTrunkModel,
    body_id: str,
    probe_view: ObservationView,
    probe_targets: np.ndarray,
    eval_view: ObservationView,
    eval_targets: np.ndarray,
    eval_gt_chart: LocalChart,
    *,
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
            "gt_cal": None,
            "gt_f1": None,
            "representation_health": None,
        }

    reg = compute_regression_metrics(eval_targets, preds)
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
    try:
        chart = build_local_chart(e_emb, k=k, metric=metric)
        gt_cal = calibrate_pair(chart, eval_gt_chart, n_permutations=n_perm_eval, seed=seed)
        gt_prf = evaluate_chart_against_ground_truth(chart, eval_gt_chart)
        gt_cal_val = float(gt_cal.calibrated_score)
        gt_f1_val = float(gt_prf["f1"])
    except ValueError:
        gt_cal_val = 0.0
        gt_f1_val = 0.0

    return {
        "finite": True,
        "holdout_r2": float(reg["r2"]),
        "holdout_mse": float(reg["mse"]),
        "frozen_probe_r2": float(probe.r2),
        "frozen_probe_mse": float(probe.mse),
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
    p: int,
    k_geo: int,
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
            "gt_s1_cal": None,
            "gt_s1_f1": None,
            "gt_t2_cal": None,
            "fourier": None,
            "representation_health": None,
        }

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
    fourier = _compute_fourier_circle_metrics(g_emb.embeddings, geo_targets, p)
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

    return {
        "finite": True,
        "val_acc": val_acc,
        "val_loss": val_loss,
        "frozen_probe_accuracy": float(probe.accuracy),
        "frozen_probe_train_accuracy": float(probe.train_accuracy),
        "gt_s1_cal": gt_s1_cal_val,
        "gt_s1_f1": gt_s1_f1_val,
        "gt_t2_cal": gt_t2_cal_val,
        "fourier": fourier,
        "representation_health": health.to_dict(),
    }


def _train_continuous_canonical_model(
    *,
    trunk_cfg: CanonicalTrunkConfig,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    seed: int,
    epochs: int = 85,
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

    adapter_frozen_ok = _verify_adapter_frozen(model, before_adapter_sd)
    return model, {
        "seed": int(seed),
        "adapter_seed": int(adapter_seed),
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


def _train_modular_canonical_model(
    *,
    trunk_cfg: CanonicalTrunkConfig,
    adapter_seed: int,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    eval_inputs: np.ndarray,
    eval_targets: np.ndarray,
    num_classes: int,
    seed: int,
    steps: int = 6000,
    lr: float = 3e-3,
    betas: tuple[float, float] = (0.9, 0.98),
    weight_decay: float = 2.0,
    eval_every: int = 100,
) -> tuple[CanonicalTrunkModel, dict[str, Any]]:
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
        int(num_classes),
        task_type="classification",
        use_target_norm=False,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)

    trainable_params = list(model.trunk.parameters()) + list(model.output_head.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        betas=betas,
        weight_decay=float(weight_decay),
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
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        optimizer.step()
        if step_idx % eval_every == 0 or step_idx == steps:
            _eval_ckpt(step_idx)

    elapsed = float(time.perf_counter() - t0)
    model.eval()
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

    return model, {
        "seed": int(seed),
        "adapter_seed": int(adapter_seed),
        "trunk_config": trunk_cfg.to_dict(),
        "trunk_param_count": int(sum(p.numel() for p in model.trunk.parameters())),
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
            "lr": float(lr),
            "betas": [float(betas[0]), float(betas[1])],
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "batch_mode": "full_batch",
            "eval_every": int(eval_every),
        },
        "curve_summary_every_500": [
            rec for rec in history if int(rec["step"]) % 500 == 0 or int(rec["step"]) == steps
        ],
    }


def _sample_continuous_anchors(
    world: PendulumWorld | LorenzWorld,
    n: int,
    seed: int,
) -> AnchorSet:
    if isinstance(world, PendulumWorld):
        return world.sample_uniform_anchors(n=n, seed=seed)
    return world.sample_anchors(n=n, seed=seed)


def _train_continuous_lobo_teachers_and_ghosts(
    *,
    world: PendulumWorld | LorenzWorld,
    prefix: str,
    horizon_steps: int,
    seed_base: int,
    k: int = _CONT_K,
    n_ghost: int = _CONT_GHOST_N,
    n_teacher_train: int = 600,
    n_layer_sel: int = 140,
    teacher_epochs: Mapping[str, int] | None = None,
) -> tuple[list[GhostGraph], GhostGraph, dict[str, Any]]:
    ep_map = {"image": 40, "sequence": 50} if teacher_epochs is None else dict(teacher_epochs)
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
            lname: build_local_chart(b, k=k, metric=_METRIC) for lname, b in embs.items()
        }

    sel_res = select_best_ghost_layers(layer_charts, n_permutations=30, seed=seed_base + 450)
    selected_layers = dict(sel_res.selected_layers)

    def _extract_one(g_seed: int) -> GhostGraph:
        g_anchors = _sample_continuous_anchors(world, n_ghost, g_seed)
        g_views = world.render_views(g_anchors)
        charts = []
        for vk, body, _ in teachers:
            lname = selected_layers[body.body_id]
            emb = body.extract_embeddings(g_views[vk], [lname])[lname]
            charts.append(build_local_chart(emb, k=k, metric=_METRIC))
        cons = extract_consensus_ghost(
            world_id=world.world_id,
            charts=charts,
            min_agreement=0.67,
            mutual=False,
            n_permutations=40,
            seed=g_seed + 50,
        )
        if cons.ghost is None:
            raise RuntimeError(
                f"Consensus Ghost returned None for {world.world_id!r} (anchor_seed={g_seed})."
            )
        return cons.ghost

    corpus_seeds = [seed_base + 900 + i for i in range(3)]
    test_seed = seed_base + 999
    corpus_ghosts = [_extract_one(s) for s in corpus_seeds]
    test_ghost = _extract_one(test_seed)

    return corpus_ghosts, test_ghost, {
        "world_id": world.world_id,
        "selected_layers": selected_layers,
        "teachers": teacher_info,
        "corpus_anchor_seeds": corpus_seeds,
        "test_anchor_seed": test_seed,
        "corpus_ghosts_topology": [_ghost_topology_summary(g, k=k) for g in corpus_ghosts],
        "test_ghost_topology": _ghost_topology_summary(test_ghost, k=k),
    }


def _train_modular_lobo_teachers_and_ghosts(
    *,
    world: ModularArithWorld,
    train_views: Mapping[str, ObservationView],
    train_targets: np.ndarray,
    eval_views: Mapping[str, ObservationView],
    eval_targets: np.ndarray,
    ghost_pool_anchors: AnchorSet,
    seed_base: int,
    n_ghost: int = _MODULAR_GHOST_N,
    k_ghost: int = _MODULAR_GHOST_K,
    teacher_steps: int = 6000,
) -> tuple[list[GhostGraph], GhostGraph, dict[str, Any]]:
    t_trans = ModTransformerBody(
        p=world.p,
        body_id="r1a_mod_teacher_transformer",
        world_id=world.world_id,
        init_seed=seed_base + 11,
        default_steps=teacher_steps,
        default_lr=1e-3,
        default_betas=(0.9, 0.98),
        default_weight_decay=1.0,
    )
    t_bin = ModBinaryMLPBody(
        p=world.p,
        body_id="r1a_mod_teacher_binary",
        world_id=world.world_id,
        init_seed=seed_base + 22,
        default_steps=teacher_steps,
        default_lr=1e-3,
        default_betas=(0.9, 0.98),
        default_weight_decay=1.0,
    )

    teacher_info: dict[str, Any] = {}
    teachers = (("tokens", t_trans, seed_base + 11), ("binary", t_bin, seed_base + 22))
    for mod, body, f_seed in teachers:
        t0 = time.perf_counter()
        body.fit(
            train_views[mod],
            train_targets,
            seed=f_seed,
            steps=teacher_steps,
            lr=1e-3,
            betas=(0.9, 0.98),
            weight_decay=1.0,
        )
        elapsed = float(time.perf_counter() - t0)
        tr_acc, _ = body.evaluate_accuracy(train_views[mod], train_targets)
        ev_acc, _ = body.evaluate_accuracy(eval_views[mod], eval_targets)
        teacher_info[body.body_id] = {
            "architecture": body.ARCHITECTURE,
            "modality": mod,
            "seed": int(f_seed),
            "steps": int(teacher_steps),
            "lr": 1e-3,
            "betas": [0.9, 0.98],
            "weight_decay": 1.0,
            "elapsed_sec": elapsed,
            "train_acc": float(tr_acc),
            "eval_acc": float(ev_acc),
        }

    def _extract_one(g_seed: int) -> tuple[GhostGraph, dict[str, Any]]:
        g_anchors = world.subsample_anchors(ghost_pool_anchors, n=n_ghost, seed=g_seed)
        g_views = world.render_views(g_anchors)
        g_targets = world.targets_for_anchors(g_anchors)
        g_gt_s1 = world.ground_truth_chart(g_anchors, k=k_ghost)
        charts = []
        for mod, body, _ in teachers:
            emb = body.extract_embeddings(g_views[mod], ["latent"])["latent"]
            charts.append(build_local_chart(emb, k=k_ghost, metric=_METRIC))
        cons = extract_consensus_ghost(
            world_id=world.world_id,
            charts=charts,
            min_agreement=0.67,
            mutual=False,
            n_permutations=60,
            seed=g_seed + 77,
        )
        if cons.ghost is None:
            raise RuntimeError(
                f"Modular 2-view Consensus Ghost returned None (anchor_seed={g_seed})."
            )
        ghost = cons.ghost
        g_chart = _ghost_to_local_chart(ghost, source_id=f"mod_ghost_{g_seed}")
        gt_cal = calibrate_pair(
            g_chart, g_gt_s1, n_permutations=60, seed=g_seed + 101, mode="jaccard"
        )
        topo = _ghost_topology_summary(ghost, k=k_ghost, targets=g_targets, p=world.p)
        topo["gt_s1_cal"] = float(gt_cal.calibrated_score)
        topo["gt_s1_p_value"] = float(gt_cal.p_value)
        topo["anchor_seed"] = int(g_seed)
        return ghost, topo

    corpus_seeds = [seed_base + 900 + i for i in range(3)]
    test_seed = seed_base + 999
    corpus_ghosts: list[GhostGraph] = []
    corpus_topos: list[dict[str, Any]] = []
    for s in corpus_seeds:
        g, t = _extract_one(s)
        corpus_ghosts.append(g)
        corpus_topos.append(t)
    test_ghost, test_topo = _extract_one(test_seed)

    # Also compute rewired null topologies on the Modular test Ghost (R-1).
    test_anchors_ref = world.subsample_anchors(ghost_pool_anchors, n=n_ghost, seed=test_seed)
    test_targets_ref = world.targets_for_anchors(test_anchors_ref)
    null_deg_preview = make_rewired_null_ghost(test_ghost, seed=seed_base + 5001, mode="degree_preserving")
    null_er_preview = make_rewired_null_ghost(test_ghost, seed=seed_base + 5002, mode="erdos_renyi")

    return corpus_ghosts, test_ghost, {
        "world_id": world.world_id,
        "lobo_excluded": "onehot",
        "teachers": teacher_info,
        "corpus_anchor_seeds": corpus_seeds,
        "test_anchor_seed": test_seed,
        "corpus_ghosts_topology": corpus_topos,
        "test_ghost_topology": test_topo,
        "test_rewired_deg_topology": _ghost_topology_summary(
            null_deg_preview, k=k_ghost, targets=test_targets_ref, p=world.p
        ),
        "test_rewired_er_topology": _ghost_topology_summary(
            null_er_preview, k=k_ghost, targets=test_targets_ref, p=world.p
        ),
    }


def _cond_z_diagnostics(
    conditioner: GhostConditioner,
    ghost: GhostGraph,
) -> dict[str, Any]:
    z = conditioner.transform(ghost).astype(np.float64)
    abs_z = np.abs(z)
    top_idx = np.argsort(abs_z)[::-1][:5]
    cond_dict = conditioner.to_dict()
    raw_mean = cond_dict["mean"]
    raw_std = cond_dict["std"]
    top_features: list[dict[str, Any]] = []
    for idx in top_idx:
        j = int(idx)
        entry: dict[str, Any] = {
            "feature_idx": j,
            "z_value": float(z[j]),
            "abs_z": float(abs_z[j]),
        }
        if raw_mean is not None and raw_std is not None:
            entry["corpus_mean"] = float(raw_mean[j])
            entry["corpus_std"] = float(raw_std[j])
        top_features.append(entry)
    return {
        "l2_norm": float(np.linalg.norm(z)),
        "max_abs_cond_z": float(np.max(abs_z)),
        "top5_abs_z_features": top_features,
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


def run_pilot(output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    # Verify exact shared trunk parameter count.
    _tmp_trunk = CanonicalMLPTrunk(_TRUNK_CFG)
    trunk_param_count = int(sum(p.numel() for p in _tmp_trunk.parameters()))
    if trunk_param_count != _EXPECTED_TRUNK_PARAMS:
        raise RuntimeError(
            f"Expected {_EXPECTED_TRUNK_PARAMS} trunk params for {_TRUNK_CFG}, got {trunk_param_count}."
        )
    del _tmp_trunk

    # ------------------------------------------------------------------
    # Prepare Worlds & Strictly Disjoint Data Splits
    # ------------------------------------------------------------------
    p_world = PendulumWorld(params=PendulumParams(length=1.0), world_id="pendulum_L1p00")
    l_world = LorenzWorld(params=LorenzParams(rho=28.0), world_id="lorenz_rho28p00")
    m_world = ModularArithWorld(p=_MODULAR_P, operation="add")

    # Continuous splits (independent seeds)
    p_train_a = _sample_continuous_anchors(p_world, 900, 11001)
    p_probe_a = _sample_continuous_anchors(p_world, 180, 11002)
    p_eval_a = _sample_continuous_anchors(p_world, 180, 11003)
    p_train_v, p_train_y = p_world.render_views(p_train_a)["numeric"], p_world.render_targets(p_train_a, horizon_steps=1)["next_state"]
    p_probe_v, p_probe_y = p_world.render_views(p_probe_a)["numeric"], p_world.render_targets(p_probe_a, horizon_steps=1)["next_state"]
    p_eval_v, p_eval_y = p_world.render_views(p_eval_a)["numeric"], p_world.render_targets(p_eval_a, horizon_steps=1)["next_state"]
    p_eval_gt = p_world.ground_truth_chart(p_eval_a, k=_CONT_K)

    l_train_a = _sample_continuous_anchors(l_world, 900, 21001)
    l_probe_a = _sample_continuous_anchors(l_world, 180, 21002)
    l_eval_a = _sample_continuous_anchors(l_world, 180, 21003)
    l_train_v, l_train_y = l_world.render_views(l_train_a)["numeric"], l_world.render_targets(l_train_a, horizon_steps=5)["next_state"]
    l_probe_v, l_probe_y = l_world.render_views(l_probe_a)["numeric"], l_world.render_targets(l_probe_a, horizon_steps=5)["next_state"]
    l_eval_v, l_eval_y = l_world.render_views(l_eval_a)["numeric"], l_world.render_targets(l_eval_a, horizon_steps=5)["next_state"]
    l_eval_gt = l_world.ground_truth_chart(l_eval_a, k=_CONT_K)

    # Modular strict 4-way disjoint split: train / probe_train / eval / ghost_pool
    m_train_a, m_val_pool = m_world.sample_split_anchors(_MODULAR_TRAIN_FRACTION, seed=42)
    rng_m = np.random.default_rng(4242)
    perm_val = rng_m.permutation(m_val_pool.anchor_ids).astype(np.int64, copy=False)
    n_probe = _MODULAR_N_PROBE_TRAIN
    n_eval = _MODULAR_N_EVAL
    n_ghost_pool = int(perm_val.shape[0]) - n_probe - n_eval
    if n_ghost_pool < _MODULAR_GHOST_N:
        raise ValueError(
            f"Insufficient ghost_pool size ({n_ghost_pool}) for Modular Ghost extraction ({_MODULAR_GHOST_N})."
        )
    m_probe_a = AnchorSet(world_id=m_world.world_id, anchor_ids=np.sort(perm_val[:n_probe]), metadata={"split": "probe_train"})
    m_eval_a = AnchorSet(world_id=m_world.world_id, anchor_ids=np.sort(perm_val[n_probe : n_probe + n_eval]), metadata={"split": "eval"})
    m_ghost_pool_a = AnchorSet(world_id=m_world.world_id, anchor_ids=np.sort(perm_val[n_probe + n_eval :]), metadata={"split": "ghost_pool"})

    # Strict runtime disjointness check (no bare assert; python -O safe).
    assert_disjoint_anchor_sets(
        {
            "train": m_train_a,
            "probe_train": m_probe_a,
            "eval": m_eval_a,
            "ghost_pool": m_ghost_pool_a,
        }
    )

    rng_geo = np.random.default_rng(4243)
    m_geo_ids = np.sort(rng_geo.choice(m_eval_a.anchor_ids, size=_MODULAR_N_GEO, replace=False)).astype(np.int64)
    m_geo_a = AnchorSet(world_id=m_world.world_id, anchor_ids=m_geo_ids, metadata={"split": "holdout_geo"})

    m_train_views, m_train_y = m_world.render_views(m_train_a), m_world.targets_for_anchors(m_train_a)
    m_probe_views, m_probe_y = m_world.render_views(m_probe_a), m_world.targets_for_anchors(m_probe_a)
    m_eval_views, m_eval_y = m_world.render_views(m_eval_a), m_world.targets_for_anchors(m_eval_a)
    m_geo_views, m_geo_y = m_world.render_views(m_geo_a), m_world.targets_for_anchors(m_geo_a)
    m_geo_gt_s1 = m_world.ground_truth_chart(m_geo_a, k=_MODULAR_K_GEO)
    m_geo_gt_t2 = m_world.torus_ground_truth_chart(m_geo_a, k=_MODULAR_K_GEO)

    # ------------------------------------------------------------------
    # Diagnostic 1: 3-World CanonicalTrunkModel Supervised Convergence
    # ------------------------------------------------------------------
    print("[1/4] Training 3-world CanonicalTrunkModel corpus (3 seeds x 3 worlds)...", flush=True)
    p_models: list[CanonicalTrunkModel] = []
    l_models: list[CanonicalTrunkModel] = []
    m_models: list[CanonicalTrunkModel] = []
    p_ids: list[str] = []
    l_ids: list[str] = []
    m_ids: list[str] = []
    p_records: list[dict[str, Any]] = []
    l_records: list[dict[str, Any]] = []
    m_records: list[dict[str, Any]] = []

    for s_idx in range(3):
        bid = f"pendulum_L1p00_seed{s_idx:02d}"
        mod, meta = _train_continuous_canonical_model(
            trunk_cfg=_TRUNK_CFG,
            adapter_seed=_ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(p_train_v.data, dtype=np.float32),
            train_targets=p_train_y,
            seed=12000 + s_idx,
        )
        metrics = _evaluate_continuous_model(
            mod, bid, p_probe_v, p_probe_y, p_eval_v, p_eval_y, p_eval_gt,
            k=_CONT_K, metric=_METRIC, n_perm_eval=80, seed=13000 + s_idx * 17,
        )
        p_models.append(mod)
        p_ids.append(bid)
        p_records.append({"body_id": bid, "training": meta, "eval": metrics})
        print(
            f"  {bid}: R2={metrics['holdout_r2']:.4f}, probe_R2={metrics['frozen_probe_r2']:.4f}, "
            f"gt_cal={metrics['gt_cal']:.4f}, frozen={meta['adapter_frozen_verified']}, "
            f"t={meta['elapsed_sec']:.2f}s",
            flush=True,
        )

    for s_idx in range(3):
        bid = f"lorenz_rho28p00_seed{s_idx:02d}"
        mod, meta = _train_continuous_canonical_model(
            trunk_cfg=_TRUNK_CFG,
            adapter_seed=_ADAPTER_SEED_CONTINUOUS_3D,
            train_inputs=np.asarray(l_train_v.data, dtype=np.float32),
            train_targets=l_train_y,
            seed=22000 + s_idx,
        )
        metrics = _evaluate_continuous_model(
            mod, bid, l_probe_v, l_probe_y, l_eval_v, l_eval_y, l_eval_gt,
            k=_CONT_K, metric=_METRIC, n_perm_eval=80, seed=23000 + s_idx * 17,
        )
        l_models.append(mod)
        l_ids.append(bid)
        l_records.append({"body_id": bid, "training": meta, "eval": metrics})
        print(
            f"  {bid}: R2={metrics['holdout_r2']:.4f}, probe_R2={metrics['frozen_probe_r2']:.4f}, "
            f"gt_cal={metrics['gt_cal']:.4f}, frozen={meta['adapter_frozen_verified']}, "
            f"t={meta['elapsed_sec']:.2f}s",
            flush=True,
        )

    for s_idx in range(3):
        bid = f"modular_add_p59_seed{s_idx:02d}"
        mod, meta = _train_modular_canonical_model(
            trunk_cfg=_TRUNK_CFG,
            adapter_seed=_ADAPTER_SEED_MODULAR,
            train_inputs=np.asarray(m_train_views["onehot"].data, dtype=np.float32),
            train_targets=m_train_y,
            eval_inputs=np.asarray(m_eval_views["onehot"].data, dtype=np.float32),
            eval_targets=m_eval_y,
            num_classes=_MODULAR_P,
            seed=32000 + s_idx,
            steps=6000,
            lr=3e-3,
            betas=(0.9, 0.98),
            weight_decay=2.0,
            eval_every=100,
        )
        metrics = _evaluate_modular_model(
            mod, bid, m_probe_views["onehot"], m_probe_y, m_eval_views["onehot"], m_eval_y,
            m_geo_views["onehot"], m_geo_y, m_geo_gt_s1, m_geo_gt_t2,
            p=_MODULAR_P, k_geo=_MODULAR_K_GEO, metric=_METRIC, n_perm_geo=80, seed=33000 + s_idx * 17,
        )
        m_models.append(mod)
        m_ids.append(bid)
        m_records.append({"body_id": bid, "training": meta, "eval": metrics})
        print(
            f"  {bid}: val_acc={metrics['val_acc']:.4f}, probe_acc={metrics['frozen_probe_accuracy']:.4f}, "
            f"gt_s1_cal={metrics['gt_s1_cal']:.4f}, F_top5={metrics['fourier']['top5_energy_ratio']:.4f}, "
            f"t90={meta['time_to_grokking_90']}, frozen={meta['adapter_frozen_verified']}, "
            f"t={meta['elapsed_sec']:.2f}s",
            flush=True,
        )

    modular_ref_128_64: dict[str, Any] | None = None
    if any(float(r["eval"]["val_acc"]) < 0.90 for r in m_records):
        print("  [Ref] Modular (64,64) had seed(s) < 90%; running (128,64) reference comparison...", flush=True)
        ref_records: list[dict[str, Any]] = []
        for s_idx in range(3):
            bid = f"modular_ref_128_64_seed{s_idx:02d}"
            mod_r, meta_r = _train_modular_canonical_model(
                trunk_cfg=_MODULAR_REF_TRUNK_CFG,
                adapter_seed=_ADAPTER_SEED_MODULAR,
                train_inputs=np.asarray(m_train_views["onehot"].data, dtype=np.float32),
                train_targets=m_train_y,
                eval_inputs=np.asarray(m_eval_views["onehot"].data, dtype=np.float32),
                eval_targets=m_eval_y,
                num_classes=_MODULAR_P,
                seed=32000 + s_idx,
                steps=6000,
                lr=3e-3,
                betas=(0.9, 0.98),
                weight_decay=2.0,
                eval_every=100,
            )
            metrics_r = _evaluate_modular_model(
                mod_r, bid, m_probe_views["onehot"], m_probe_y, m_eval_views["onehot"], m_eval_y,
                m_geo_views["onehot"], m_geo_y, m_geo_gt_s1, m_geo_gt_t2,
                p=_MODULAR_P, k_geo=_MODULAR_K_GEO, metric=_METRIC, n_perm_geo=80, seed=34000 + s_idx * 17,
            )
            ref_records.append({"body_id": bid, "training": meta_r, "eval": metrics_r})
            print(
                f"  {bid}: val_acc={metrics_r['val_acc']:.4f}, probe_acc={metrics_r['frozen_probe_accuracy']:.4f}, "
                f"gt_s1_cal={metrics_r['gt_s1_cal']:.4f}, t90={meta_r['time_to_grokking_90']}, "
                f"t={meta_r['elapsed_sec']:.2f}s",
                flush=True,
            )
        modular_ref_128_64 = {
            "trunk_config": _MODULAR_REF_TRUNK_CFG.to_dict(),
            "models": ref_records,
            "summary": {
                "val_acc": _scalar_summary([float(r["eval"]["val_acc"]) for r in ref_records]),
                "frozen_probe_accuracy": _scalar_summary([float(r["eval"]["frozen_probe_accuracy"]) for r in ref_records]),
                "gt_s1_cal": _scalar_summary([float(r["eval"]["gt_s1_cal"]) for r in ref_records]),
            },
        }

    # ------------------------------------------------------------------
    # Diagnostic 2: 2-Stage Cross-Domain Canonical Alignment (9 models)
    # ------------------------------------------------------------------
    print("[2/4] Running 2-stage exact Hungarian alignment across 9 models...", flush=True)
    models_by_domain = {"pendulum": p_models, "lorenz": l_models, "modular": m_models}
    ids_by_domain = {"pendulum": p_ids, "lorenz": l_ids, "modular": m_ids}
    align_report = align_canonical_trunk_corpus(
        models_by_domain,
        anchor_domain="pendulum",
        max_iters=15,
        probe_seed=9100,
        model_ids_by_domain=ids_by_domain,
    )
    align_dict = align_report.to_dict()
    print(
        f"  max_fwd_diff={align_report.max_forward_discrepancy:.3e}, "
        f"within_L2: {align_dict['before']['combined_within_l2']['mean']:.3f} -> "
        f"{align_dict['after']['combined_within_l2']['mean']:.3f}",
        flush=True,
    )

    # Pack aligned trunk weights in deterministic domain order.
    ordered_entries: list[tuple[str, str, int, CanonicalTrunkModel]] = []
    for dname in ("pendulum", "lorenz", "modular"):
        for idx, (bid, mod) in enumerate(zip(ids_by_domain[dname], models_by_domain[dname])):
            ordered_entries.append((dname, bid, idx, mod))

    aligned_trunk_weights = np.stack(
        [entry[3].pack_trunk_weights() for entry in ordered_entries],
        axis=0,
    ).astype(np.float32)
    corpus_weight_l2s = np.linalg.norm(aligned_trunk_weights.astype(np.float64), axis=1)
    corpus_mean_l2 = float(np.mean(corpus_weight_l2s))
    per_domain_weight_l2 = {
        "pendulum": _scalar_summary(corpus_weight_l2s[0:3].tolist()),
        "lorenz": _scalar_summary(corpus_weight_l2s[3:6].tolist()),
        "modular": _scalar_summary(corpus_weight_l2s[6:9].tolist()),
        "all": _scalar_summary(corpus_weight_l2s.tolist()),
    }

    # ------------------------------------------------------------------
    # Diagnostic 3: SVD Reconstruction Ceiling (latent_dim in 4, 6, 8)
    # ------------------------------------------------------------------
    print("[3/4] Evaluating SVD reconstruction ceiling at latent_dim in (4, 6, 8)...", flush=True)
    svd_latent_dims = (4, 6, 8)
    svd_raw = evaluate_svd_reconstruction_ceiling(aligned_trunk_weights, svd_latent_dims)

    def _eval_weight_matrix_by_domain(weight_mat: np.ndarray, tag: str) -> dict[str, Any]:
        p_evals, l_evals, m_evals = [], [], []
        for row_idx, (dname, bid, _, tmpl) in enumerate(ordered_entries):
            recon_model = _clone_model_with_trunk_weights(tmpl, weight_mat[row_idx])
            if dname == "pendulum":
                p_evals.append(
                    _evaluate_continuous_model(
                        recon_model, f"{bid}_{tag}", p_probe_v, p_probe_y, p_eval_v, p_eval_y, p_eval_gt,
                        k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=41000 + row_idx * 13,
                    )
                )
            elif dname == "lorenz":
                l_evals.append(
                    _evaluate_continuous_model(
                        recon_model, f"{bid}_{tag}", l_probe_v, l_probe_y, l_eval_v, l_eval_y, l_eval_gt,
                        k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=42000 + row_idx * 13,
                    )
                )
            else:
                m_evals.append(
                    _evaluate_modular_model(
                        recon_model, f"{bid}_{tag}", m_probe_views["onehot"], m_probe_y,
                        m_eval_views["onehot"], m_eval_y, m_geo_views["onehot"], m_geo_y,
                        m_geo_gt_s1, m_geo_gt_t2,
                        p=_MODULAR_P, k_geo=_MODULAR_K_GEO, metric=_METRIC, n_perm_geo=60,
                        seed=43000 + row_idx * 13,
                    )
                )
        return {
            "pendulum": {
                "holdout_r2": _scalar_summary([float(e["holdout_r2"]) for e in p_evals if e["finite"]]),
                "frozen_probe_r2": _scalar_summary([float(e["frozen_probe_r2"]) for e in p_evals if e["finite"]]),
                "gt_cal": _scalar_summary([float(e["gt_cal"]) for e in p_evals if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in p_evals if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in p_evals if e["finite"]]),
                "per_seed": p_evals,
            },
            "lorenz": {
                "holdout_r2": _scalar_summary([float(e["holdout_r2"]) for e in l_evals if e["finite"]]),
                "frozen_probe_r2": _scalar_summary([float(e["frozen_probe_r2"]) for e in l_evals if e["finite"]]),
                "gt_cal": _scalar_summary([float(e["gt_cal"]) for e in l_evals if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in l_evals if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in l_evals if e["finite"]]),
                "per_seed": l_evals,
            },
            "modular": {
                "val_acc": _scalar_summary([float(e["val_acc"]) for e in m_evals if e["finite"]]),
                "frozen_probe_accuracy": _scalar_summary([float(e["frozen_probe_accuracy"]) for e in m_evals if e["finite"]]),
                "gt_s1_cal": _scalar_summary([float(e["gt_s1_cal"]) for e in m_evals if e["finite"]]),
                "fourier_top5": _scalar_summary([float(e["fourier"]["top5_energy_ratio"]) for e in m_evals if e["finite"]]),
                "any_collapsed": any(bool(e["representation_health"]["is_collapsed"]) for e in m_evals if e["finite"]),
                "effective_rank": _scalar_summary([float(e["representation_health"]["effective_rank"]) for e in m_evals if e["finite"]]),
                "per_seed": m_evals,
            },
        }

    svd_ceiling_out: dict[str, Any] = {
        "full_aligned_baseline": _eval_weight_matrix_by_domain(aligned_trunk_weights, "full_aligned"),
        "by_latent_dim": {},
    }
    for d in svd_latent_dims:
        entry = svd_raw[d]
        dom_metrics = _eval_weight_matrix_by_domain(entry["reconstructed_weights"], f"svd_d{d}")
        svd_ceiling_out["by_latent_dim"][str(d)] = {
            "requested_latent_dim": int(entry["requested_latent_dim"]),
            "effective_latent_dim": int(entry["effective_latent_dim"]),
            "explained_variance_ratio": float(entry["explained_variance_ratio"]),
            "mean_rel_l2_error": float(entry["mean_rel_l2_error"]),
            "max_rel_l2_error": float(entry["max_rel_l2_error"]),
            "per_sample_rel_l2_error": entry["per_sample_rel_l2_error"],
            "domains": dom_metrics,
        }
        print(
            f"  d={d}: exp_var={entry['explained_variance_ratio']:.4f}, "
            f"rel_err={entry['mean_rel_l2_error']:.4f} | "
            f"P_probe_R2={dom_metrics['pendulum']['frozen_probe_r2']['mean']:.4f}, "
            f"L_probe_R2={dom_metrics['lorenz']['frozen_probe_r2']['mean']:.4f}, "
            f"M_probe_acc={dom_metrics['modular']['frozen_probe_accuracy']['mean']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Diagnostic 4: 75-dim GhostConditioner & WeightDiffusion Stability
    # ------------------------------------------------------------------
    print("[4/4] Training LOBO teachers, extracting Ghosts, & testing 75-dim Conditioner + WD stability...", flush=True)
    p_ghosts, p_test_ghost, p_ghost_diag = _train_continuous_lobo_teachers_and_ghosts(
        world=p_world, prefix="r1a_pendulum", horizon_steps=1, seed_base=510000
    )
    l_ghosts, l_test_ghost, l_ghost_diag = _train_continuous_lobo_teachers_and_ghosts(
        world=l_world, prefix="r1a_lorenz", horizon_steps=5, seed_base=520000
    )
    m_ghosts, m_test_ghost, m_ghost_diag = _train_modular_lobo_teachers_and_ghosts(
        world=m_world,
        train_views=m_train_views,
        train_targets=m_train_y,
        eval_views=m_eval_views,
        eval_targets=m_eval_y,
        ghost_pool_anchors=m_ghost_pool_a,
        seed_base=530000,
    )

    corpus_ghosts = [*p_ghosts, *l_ghosts, *m_ghosts]
    test_ghosts = {"pendulum": p_test_ghost, "lorenz": l_test_ghost, "modular": m_test_ghost}
    swapped_target_map = {"pendulum": "lorenz", "lorenz": "modular", "modular": "pendulum"}

    rewired_deg_ghosts = {
        d: make_rewired_null_ghost(g, seed=610000 + idx, mode="degree_preserving")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }
    rewired_er_ghosts = {
        d: make_rewired_null_ghost(g, seed=620000 + idx, mode="erdos_renyi")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }

    cond_cfg = GhostConditionConfig()
    conditioner = GhostConditioner(cond_cfg)
    corpus_cond_mat = conditioner.fit_transform(corpus_ghosts).astype(np.float64)
    if conditioner.feature_dim != _EXPECTED_COND_DIM:
        raise RuntimeError(
            f"Expected default GhostConditioner feature_dim={_EXPECTED_COND_DIM}, got {conditioner.feature_dim}."
        )

    cond_slices = {
        "pendulum": corpus_cond_mat[0:3],
        "lorenz": corpus_cond_mat[3:6],
        "modular": corpus_cond_mat[6:9],
    }
    inter_world_cond_l2: dict[str, dict[str, float]] = {}
    world_names = ("pendulum", "lorenz", "modular")
    for ia in range(len(world_names)):
        for ib in range(ia + 1, len(world_names)):
            wa, wb = world_names[ia], world_names[ib]
            dists = [
                float(np.linalg.norm(cond_slices[wa][r] - cond_slices[wb][c]))
                for r in range(3)
                for c in range(3)
            ]
            cent_d = float(
                np.linalg.norm(np.mean(cond_slices[wa], axis=0) - np.mean(cond_slices[wb], axis=0))
            )
            inter_world_cond_l2[f"{wa}__vs__{wb}"] = {
                "pairwise_mean": float(np.mean(dists)),
                "pairwise_min": float(np.min(dists)),
                "pairwise_max": float(np.max(dists)),
                "centroid_l2": cent_d,
            }

    within_world_cond_l2 = {}
    for wname in world_names:
        mat = cond_slices[wname]
        dists = [float(np.linalg.norm(mat[i] - mat[j])) for i in range(3) for j in range(i + 1, 3)]
        within_world_cond_l2[wname] = {
            "pairwise_mean": float(np.mean(dists)),
            "pairwise_max": float(np.max(dists)),
        }

    test_cond_diagnostics: dict[str, Any] = {}
    global_max_abs_z = 0.0
    for wname in world_names:
        z_orig = conditioner.transform(test_ghosts[wname]).astype(np.float64)
        z_deg = conditioner.transform(rewired_deg_ghosts[wname]).astype(np.float64)
        z_er = conditioner.transform(rewired_er_ghosts[wname]).astype(np.float64)
        d_orig = _cond_z_diagnostics(conditioner, test_ghosts[wname])
        d_deg = _cond_z_diagnostics(conditioner, rewired_deg_ghosts[wname])
        d_er = _cond_z_diagnostics(conditioner, rewired_er_ghosts[wname])
        global_max_abs_z = max(
            global_max_abs_z,
            d_orig["max_abs_cond_z"],
            d_deg["max_abs_cond_z"],
            d_er["max_abs_cond_z"],
        )
        test_cond_diagnostics[wname] = {
            "orig": d_orig,
            "rewired_deg": d_deg,
            "rewired_er": d_er,
            "orig_vs_rewired_deg_l2": float(np.linalg.norm(z_orig - z_deg)),
            "orig_vs_rewired_er_l2": float(np.linalg.norm(z_orig - z_er)),
            "rewired_deg_vs_er_l2": float(np.linalg.norm(z_deg - z_er)),
        }
        print(
            f"  cond[{wname}]: max|z| orig={d_orig['max_abs_cond_z']:.2f}, "
            f"rewired_deg={d_deg['max_abs_cond_z']:.2f}, rewired_er={d_er['max_abs_cond_z']:.2f} | "
            f"L2 orig-deg={np.linalg.norm(z_orig - z_deg):.2f}, orig-er={np.linalg.norm(z_orig - z_er):.2f}",
            flush=True,
        )

    corpus_max_abs_z = float(np.max(np.abs(corpus_cond_mat)))

    # Fit lightweight ConditionalWeightDiffusion (unmodified weight_diffusion.py).
    diff_cfg = WeightDiffusionConfig(
        latent_dim=8,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=35,
        epochs=200,
        batch_size=9,
        lr=2e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        grad_clip_norm=5.0,
        seed=90001,
        condition_config=cond_cfg,
    )
    diffusion = ConditionalWeightDiffusion(diff_cfg)
    t0_wd = time.perf_counter()
    wd_train_res = diffusion.fit(aligned_trunk_weights, corpus_ghosts)
    wd_train_elapsed = float(time.perf_counter() - t0_wd)

    sample_seeds = (0, 1, 2)
    sampling_stability: dict[str, Any] = {}
    for wname in world_names:
        swap_w = swapped_target_map[wname]
        cond_ghosts = {
            "matched": test_ghosts[wname],
            "swapped": test_ghosts[swap_w],
            "rewired_deg": rewired_deg_ghosts[wname],
            "rewired_er": rewired_er_ghosts[wname],
        }
        tmpl = models_by_domain[wname][0]
        world_res: dict[str, Any] = {"swapped_source_world": swap_w, "conditions": {}}
        for cname, c_ghost in cond_ghosts.items():
            per_seed_runs: list[dict[str, Any]] = []
            for s_val in sample_seeds:
                try:
                    gen_w = diffusion.sample_weights(c_ghost, seed=91000 + s_val)
                except ValueError as exc:
                    per_seed_runs.append(
                        {
                            "sample_seed": int(s_val),
                            "status": "non_finite_error",
                            "isfinite": False,
                            "error": str(exc),
                        }
                    )
                    continue

                w_norm = float(np.linalg.norm(gen_w.astype(np.float64)))
                w_ratio = float(w_norm / max(corpus_mean_l2, _EPS))
                recon_m = _clone_model_with_trunk_weights(tmpl, gen_w)
                probe_view_w = (
                    p_eval_v if wname == "pendulum" else l_eval_v if wname == "lorenz" else m_geo_views["onehot"]
                )
                try:
                    emb = _extract_latent_bundle(recon_m, f"wd_{wname}_{cname}_s{s_val}", probe_view_w)
                    health = check_representation_health(emb).to_dict()
                    act_finite = True
                    act_error = None
                except ValueError as exc:
                    health = None
                    act_finite = False
                    act_error = str(exc)

                run_entry: dict[str, Any] = {
                    "sample_seed": int(s_val),
                    "status": "ok",
                    "isfinite": True,
                    "weight_l2_norm": w_norm,
                    "weight_l2_ratio_to_corpus_mean": w_ratio,
                    "activation_isfinite": act_finite,
                    "representation_health": health,
                }
                if act_error is not None:
                    run_entry["activation_error"] = act_error
                per_seed_runs.append(run_entry)

            ok_runs = [r for r in per_seed_runs if r["status"] == "ok"]
            n_err = len(per_seed_runs) - len(ok_runs)
            ratios = [float(r["weight_l2_ratio_to_corpus_mean"]) for r in ok_runs]
            norms = [float(r["weight_l2_norm"]) for r in ok_runs]
            health_ok = [r["representation_health"] for r in ok_runs if r["representation_health"] is not None]
            world_res["conditions"][cname] = {
                "n_seeds": len(sample_seeds),
                "n_ok": len(ok_runs),
                "n_non_finite_error": n_err,
                "weight_l2_norm": _scalar_summary(norms) if norms else None,
                "weight_l2_ratio_to_corpus_mean": _scalar_summary(ratios) if ratios else None,
                "any_collapsed": any(bool(h["is_collapsed"]) for h in health_ok) if health_ok else None,
                "effective_rank": _scalar_summary([float(h["effective_rank"]) for h in health_ok]) if health_ok else None,
                "per_seed": per_seed_runs,
            }
            ratio_str = f"{np.mean(ratios):.2f}x" if ratios else "N/A(err)"
            eff_r_str = (
                f"{np.mean([float(h['effective_rank']) for h in health_ok]):.2f}"
                if health_ok
                else "N/A"
            )
            print(
                f"  WD[{wname}/{cname}]: ok={len(ok_runs)}/{len(sample_seeds)}, "
                f"norm_ratio={ratio_str}, eff_rank={eff_r_str}",
                flush=True,
            )
        sampling_stability[wname] = world_res

    total_elapsed = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "schema_version": "r1a_pilot_diagnostics_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_sec": total_elapsed,
        "canonical_trunk_config": _TRUNK_CFG.to_dict(),
        "canonical_trunk_param_count": trunk_param_count,
        "data_splits": {
            "pendulum": {
                "world_id": p_world.world_id,
                "length": 1.0,
                "horizon_steps": 1,
                "n_train": int(p_train_a.n_anchors),
                "n_probe_train": int(p_probe_a.n_anchors),
                "n_eval": int(p_eval_a.n_anchors),
                "k": _CONT_K,
                "metric": _METRIC,
                "adapter_seed": _ADAPTER_SEED_CONTINUOUS_3D,
                "use_input_norm": True,
                "use_target_norm": True,
            },
            "lorenz": {
                "world_id": l_world.world_id,
                "rho": 28.0,
                "horizon_steps": 5,
                "n_train": int(l_train_a.n_anchors),
                "n_probe_train": int(l_probe_a.n_anchors),
                "n_eval": int(l_eval_a.n_anchors),
                "k": _CONT_K,
                "metric": _METRIC,
                "adapter_seed": _ADAPTER_SEED_CONTINUOUS_3D,
                "use_input_norm": True,
                "use_target_norm": True,
            },
            "modular": {
                "world_id": m_world.world_id,
                "p": _MODULAR_P,
                "operation": "add",
                "train_fraction": _MODULAR_TRAIN_FRACTION,
                "n_train": int(m_train_a.n_anchors),
                "n_probe_train": int(m_probe_a.n_anchors),
                "probe_train_unique_classes": int(np.unique(m_probe_y).shape[0]),
                "n_eval": int(m_eval_a.n_anchors),
                "n_holdout_geo": int(m_geo_a.n_anchors),
                "k_geo": _MODULAR_K_GEO,
                "n_ghost_pool": int(m_ghost_pool_a.n_anchors),
                "ghost_n": _MODULAR_GHOST_N,
                "ghost_k": _MODULAR_GHOST_K,
                "disjoint_anchor_sets_verified": True,
                "adapter_seed": _ADAPTER_SEED_MODULAR,
                "use_input_norm": False,
                "use_target_norm": False,
            },
        },
        "supervised_convergence": {
            "pendulum": {
                "models": p_records,
                "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in p_records),
                "summary": {
                    "holdout_r2": _scalar_summary([float(r["eval"]["holdout_r2"]) for r in p_records]),
                    "frozen_probe_r2": _scalar_summary([float(r["eval"]["frozen_probe_r2"]) for r in p_records]),
                    "gt_cal": _scalar_summary([float(r["eval"]["gt_cal"]) for r in p_records]),
                    "elapsed_sec": _scalar_summary([float(r["training"]["elapsed_sec"]) for r in p_records]),
                },
            },
            "lorenz": {
                "models": l_records,
                "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in l_records),
                "summary": {
                    "holdout_r2": _scalar_summary([float(r["eval"]["holdout_r2"]) for r in l_records]),
                    "frozen_probe_r2": _scalar_summary([float(r["eval"]["frozen_probe_r2"]) for r in l_records]),
                    "gt_cal": _scalar_summary([float(r["eval"]["gt_cal"]) for r in l_records]),
                    "elapsed_sec": _scalar_summary([float(r["training"]["elapsed_sec"]) for r in l_records]),
                },
            },
            "modular": {
                "models": m_records,
                "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in m_records),
                "summary": {
                    "val_acc": _scalar_summary([float(r["eval"]["val_acc"]) for r in m_records]),
                    "frozen_probe_accuracy": _scalar_summary([float(r["eval"]["frozen_probe_accuracy"]) for r in m_records]),
                    "gt_s1_cal": _scalar_summary([float(r["eval"]["gt_s1_cal"]) for r in m_records]),
                    "fourier_top5": _scalar_summary([float(r["eval"]["fourier"]["top5_energy_ratio"]) for r in m_records]),
                    "effective_frequencies": _scalar_summary([float(r["eval"]["fourier"]["effective_frequencies"]) for r in m_records]),
                    "elapsed_sec": _scalar_summary([float(r["training"]["elapsed_sec"]) for r in m_records]),
                },
            },
            "modular_reference_hidden_128_64": modular_ref_128_64,
        },
        "alignment_diagnostics": {
            **align_dict,
            "aligned_trunk_weight_l2_by_domain": per_domain_weight_l2,
        },
        "svd_recon_ceiling": svd_ceiling_out,
        "ghost_and_diffusion_diagnostics": {
            "lobo_ghosts": {
                "pendulum": p_ghost_diag,
                "lorenz": l_ghost_diag,
                "modular": m_ghost_diag,
            },
            "conditioner": {
                "config": cond_cfg.to_dict(),
                "feature_dim": int(conditioner.feature_dim),
                "corpus_max_abs_cond_z": corpus_max_abs_z,
                "global_test_and_null_max_abs_cond_z": global_max_abs_z,
                "within_world_cond_l2": within_world_cond_l2,
                "inter_world_cond_l2": inter_world_cond_l2,
                "test_and_null_diagnostics": test_cond_diagnostics,
            },
            "weight_diffusion": {
                "config": diff_cfg.to_dict(),
                "train_elapsed_sec": wd_train_elapsed,
                "corpus_trunk_weight_l2_mean": corpus_mean_l2,
                "train_result": {
                    "n_samples": wd_train_res.n_samples,
                    "raw_weight_dim": wd_train_res.raw_weight_dim,
                    "latent_dim": wd_train_res.latent_dim,
                    "explained_variance_ratio": wd_train_res.explained_variance_ratio,
                    "initial_loss": wd_train_res.initial_loss,
                    "final_loss": wd_train_res.final_loss,
                },
                "sampling_stability": sampling_stability,
            },
        },
    }

    out_path = output_dir / "r1a_pilot_diagnostics.json"
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved R1-A pilot diagnostics to: {out_path} (total {total_elapsed:.1f}s)", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Project Ghost R1-A 3-world canonical trunk feasibility pilot diagnostics."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp09_unified_3world_wd"),
        help="Output directory for r1a_pilot_diagnostics.json.",
    )
    args = parser.parse_args(argv)
    run_pilot(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
