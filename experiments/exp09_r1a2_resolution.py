"""Batch R1-A.2: Resolve the 3 R1-A Pilot Issues & Pre-R1-B Go/Pivot Diagnostics.

Addresses exactly three targeted items identified in Batch R1-A without modifying
``exp09_r1a_pilot.py`` or ``r1a_pilot_diagnostics.json``:
1. Measure stabilized ``ConditionalWeightDiffusion`` (``cond_z_clip=10.0``,
   ``use_cond_layernorm=True``) against raw outlier ``|z|`` and weight-norm inflation
   (plus an OFAT unstabilized control on the identical Grokked 9-trunk corpus).
2. Find a stable Grokking recipe for Modular Z_59 with a frozen semi-orthogonal
   ``InputAdapter`` at ``train_fraction=0.5``, comparing Candidate A
   ``hidden_dims=(64, 64), latent_dim=32`` (14,496 params) vs Candidate B
   ``hidden_dims=(128, 64), latent_dim=32`` (26,848 params) over 15,000 steps across
   3 seeds, then re-measure 2-stage Hungarian alignment and SVD reconstruction ceiling
   (``latent_dim in (4, 6, 8)``) on the Grokked 3-world corpus.
3. Scan Modular LOBO Ghost connectivity across ``k_ghost in (15, 25, 35, 45)`` on
   ``n_ghost=240``, select the healthiest non-degenerate ``k_ghost`` strictly from
   corpus topology (``d0 <= 0.90``), and run a stabilized 0-grad causal pilot
   (``random_init``, ``matched``, ``swapped``, ``rewired_deg``, ``rewired_er``).

Usage:
    python experiments/exp09_r1a2_resolution.py
    python experiments/exp09_r1a2_resolution.py --output-dir artifacts/exp09_unified_3world_wd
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
_CANDIDATE_A_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
_CANDIDATE_B_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(128, 64),
    latent_dim=32,
    activation="gelu",
)
_EXPECTED_PARAMS_A = 14496
_EXPECTED_PARAMS_B = 26848

_ADAPTER_SEED_CONTINUOUS_3D = 1001
_ADAPTER_SEED_MODULAR = 1002
_MODULAR_P = 59
_MODULAR_TRAIN_FRACTION = 0.5
_MODULAR_N_PROBE_TRAIN = 600
_MODULAR_N_EVAL = 400
_MODULAR_N_GEO = 240
_MODULAR_K_GEO = 15
_MODULAR_GHOST_N = 240
_MODULAR_K_SCAN: tuple[int, ...] = (15, 25, 35, 45)
_MODULAR_STEPS = 15000
_MODULAR_LR = 3e-3
_MODULAR_BETAS = (0.9, 0.98)
_MODULAR_WD = 1.0
_MODULAR_EVAL_EVERY = 100
_MODULAR_SEEDS: tuple[int, ...] = (32000, 32001, 32002)

_CONT_K = 10
_CONT_GHOST_N = 160
_METRIC = "cosine"
_EXPECTED_COND_DIM = 75
_COND_Z_CLIP = 10.0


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
            "gt_cal": None,
            "gt_f1": None,
            "representation_health": None,
        }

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
            "gt_s1_cal": None,
            "gt_s1_f1": None,
            "gt_t2_cal": None,
            "fourier": None,
            "representation_health": None,
        }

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
    steps: int = _MODULAR_STEPS,
    lr: float = _MODULAR_LR,
    betas: tuple[float, float] = _MODULAR_BETAS,
    weight_decay: float = _MODULAR_WD,
    eval_every: int = _MODULAR_EVAL_EVERY,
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
    init_trunk_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))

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

    return model, {
        "seed": int(seed),
        "adapter_seed": int(adapter_seed),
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
            "lr": float(lr),
            "betas": [float(betas[0]), float(betas[1])],
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "batch_mode": "full_batch",
            "eval_every": int(eval_every),
        },
        "curve_summary_every_1000": [
            rec for rec in history if int(rec["step"]) % 1000 == 0 or int(rec["step"]) == steps
        ],
    }


def _candidate_passes(records: Sequence[Mapping[str, Any]]) -> bool:
    return all(
        bool(r["training"]["adapter_frozen_verified"])
        and bool(r["eval"]["finite"])
        and float(r["eval"]["val_acc"]) >= 0.95
        and float(r["eval"]["frozen_probe_accuracy"]) >= 0.80
        and float(r["eval"]["fourier"]["top5_energy_ratio"]) >= 0.70
        for r in records
    )


def _summarize_modular_candidate(
    name: str,
    cfg: CanonicalTrunkConfig,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    t90s = [r["training"]["time_to_grokking_90"] for r in records]
    min_posts = [r["training"]["min_post_t90_val_acc"] for r in records]
    return {
        "candidate_name": name,
        "trunk_config": cfg.to_dict(),
        "trunk_param_count": int(records[0]["training"]["trunk_param_count"]),
        "passes_all_gates": _candidate_passes(records),
        "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in records),
        "models": list(records),
        "summary": {
            "val_acc": _scalar_summary([float(r["eval"]["val_acc"]) for r in records]),
            "peak_val_acc": _scalar_summary([float(r["training"]["peak_val_acc"]) for r in records]),
            "frozen_probe_accuracy": _scalar_summary(
                [float(r["eval"]["frozen_probe_accuracy"]) for r in records]
            ),
            "gt_s1_cal": _scalar_summary([float(r["eval"]["gt_s1_cal"]) for r in records]),
            "fourier_top5": _scalar_summary(
                [float(r["eval"]["fourier"]["top5_energy_ratio"]) for r in records]
            ),
            "effective_frequencies": _scalar_summary(
                [float(r["eval"]["fourier"]["effective_frequencies"]) for r in records]
            ),
            "final_trunk_weight_l2": _scalar_summary(
                [float(r["training"]["final_trunk_weight_l2"]) for r in records]
            ),
            "initial_trunk_weight_l2": _scalar_summary(
                [float(r["training"]["initial_trunk_weight_l2"]) for r in records]
            ),
            "time_to_grokking_90_values": t90s,
            "min_post_t90_val_acc_values": min_posts,
            "elapsed_sec": _scalar_summary([float(r["training"]["elapsed_sec"]) for r in records]),
        },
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


def _scan_modular_lobo_ghosts(
    *,
    world: ModularArithWorld,
    train_views: Mapping[str, ObservationView],
    train_targets: np.ndarray,
    eval_views: Mapping[str, ObservationView],
    eval_targets: np.ndarray,
    ghost_pool_anchors: AnchorSet,
    seed_base: int,
    n_ghost: int = _MODULAR_GHOST_N,
    k_values: Sequence[int] = _MODULAR_K_SCAN,
    teacher_steps: int = 6000,
) -> tuple[int, list[GhostGraph], GhostGraph, dict[str, Any]]:
    t_trans = ModTransformerBody(
        p=world.p,
        body_id="r1a2_mod_teacher_transformer",
        world_id=world.world_id,
        init_seed=seed_base + 11,
        default_steps=teacher_steps,
        default_lr=1e-3,
        default_betas=(0.9, 0.98),
        default_weight_decay=1.0,
    )
    t_bin = ModBinaryMLPBody(
        p=world.p,
        body_id="r1a2_mod_teacher_binary",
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
        print(
            f"  [Modular teacher] {body.body_id}: train_acc={tr_acc:.4f}, eval_acc={ev_acc:.4f}, "
            f"t={elapsed:.1f}s",
            flush=True,
        )

    corpus_seeds = [seed_base + 900 + i for i in range(3)]
    test_seed = seed_base + 999

    # Precompute teacher embeddings on each fixed anchor subset so k_ghost comparison is exact.
    emb_cache: dict[int, tuple[np.ndarray, AnchorSet, list[EmbeddingBundle]]] = {}
    for g_seed in (*corpus_seeds, test_seed):
        g_anchors = world.subsample_anchors(ghost_pool_anchors, n=n_ghost, seed=g_seed)
        g_views = world.render_views(g_anchors)
        g_targets = world.targets_for_anchors(g_anchors)
        embs = [body.extract_embeddings(g_views[mod], ["latent"])["latent"] for mod, body, _ in teachers]
        emb_cache[g_seed] = (g_targets, g_anchors, embs)

    def _extract_for_k(g_seed: int, k_val: int) -> tuple[GhostGraph, dict[str, Any]]:
        g_targets, g_anchors, embs = emb_cache[g_seed]
        g_gt_s1 = world.ground_truth_chart(g_anchors, k=k_val)
        charts = [build_local_chart(e, k=k_val, metric=_METRIC) for e in embs]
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
                f"Modular 2-view Consensus Ghost returned None (anchor_seed={g_seed}, k={k_val})."
            )
        ghost = cons.ghost
        g_chart = _ghost_to_local_chart(ghost, source_id=f"mod_ghost_{g_seed}_k{k_val}")
        gt_cal = calibrate_pair(
            g_chart, g_gt_s1, n_permutations=60, seed=g_seed + 101, mode="jaccard"
        )
        topo = _ghost_topology_summary(ghost, k=k_val, targets=g_targets, p=world.p)
        topo["gt_s1_cal"] = float(gt_cal.calibrated_score)
        topo["gt_s1_p_value"] = float(gt_cal.p_value)
        topo["anchor_seed"] = int(g_seed)
        return ghost, topo

    scan_results: dict[str, Any] = {}
    ghosts_by_k: dict[int, tuple[list[GhostGraph], GhostGraph]] = {}
    best_k: int | None = None
    best_score = -float("inf")

    for k_val in k_values:
        c_ghosts: list[GhostGraph] = []
        c_topos: list[dict[str, Any]] = []
        for s in corpus_seeds:
            g, t = _extract_for_k(s, k_val)
            c_ghosts.append(g)
            c_topos.append(t)
        t_ghost, t_topo = _extract_for_k(test_seed, k_val)
        ghosts_by_k[k_val] = (c_ghosts, t_ghost)

        lcc_mean = float(np.mean([float(t["largest_component_ratio"]) for t in c_topos]))
        iso_mean = float(np.mean([float(t["isolated_node_ratio"]) for t in c_topos]))
        ncc_mean = float(np.mean([float(t["n_cc"]) for t in c_topos]))
        edges_mean = float(np.mean([float(t["n_edges"]) for t in c_topos]))
        dens_mean = float(np.mean([float(t["density"]) for t in c_topos]))
        d0_mean = float(np.mean([float(t["distance_classes"]["d0_fraction"]) for t in c_topos]))
        d1_mean = float(np.mean([float(t["distance_classes"]["d1_fraction"]) for t in c_topos]))
        d2p_mean = float(np.mean([float(t["distance_classes"]["d2_plus_fraction"]) for t in c_topos]))
        gt_cal_mean = float(np.mean([float(t["gt_s1_cal"]) for t in c_topos]))
        valid_non_deg = d0_mean <= 0.90
        health_score = lcc_mean + 2.0 * d1_mean - 0.5 * iso_mean

        scan_results[str(k_val)] = {
            "k_ghost": int(k_val),
            "n_ghost": int(n_ghost),
            "corpus_mean": {
                "n_edges": edges_mean,
                "density": dens_mean,
                "n_cc": ncc_mean,
                "largest_component_ratio": lcc_mean,
                "isolated_node_ratio": iso_mean,
                "d0_fraction": d0_mean,
                "d1_fraction": d1_mean,
                "d2_plus_fraction": d2p_mean,
                "gt_s1_cal": gt_cal_mean,
            },
            "non_degenerate_d0_le_090": valid_non_deg,
            "selection_score": float(health_score),
            "corpus_ghosts_topology": c_topos,
            "test_ghost_topology": t_topo,
        }
        print(
            f"  [k_ghost={k_val}] edges={edges_mean:.0f}, dens={dens_mean:.4f}, n_cc={ncc_mean:.1f}, "
            f"LCC={lcc_mean:.3f}, iso={iso_mean:.3f}, d0/d1/d2+={d0_mean:.3f}/{d1_mean:.3f}/{d2p_mean:.3f}, "
            f"gt_s1_cal={gt_cal_mean:.4f}, score={health_score:.4f}",
            flush=True,
        )
        if valid_non_deg and health_score > best_score:
            best_score = health_score
            best_k = int(k_val)

    if best_k is None:
        best_k = int(k_values[-1])

    sel_corpus_ghosts, sel_test_ghost = ghosts_by_k[best_k]
    test_targets_ref = emb_cache[test_seed][0]
    null_deg_preview = make_rewired_null_ghost(sel_test_ghost, seed=seed_base + 5001, mode="degree_preserving")
    null_er_preview = make_rewired_null_ghost(sel_test_ghost, seed=seed_base + 5002, mode="erdos_renyi")

    return best_k, sel_corpus_ghosts, sel_test_ghost, {
        "world_id": world.world_id,
        "lobo_excluded": "onehot",
        "teachers": teacher_info,
        "n_ghost": int(n_ghost),
        "k_scan_values": [int(k) for k in k_values],
        "selection_rule": "strictly on corpus Ghosts: d0_mean <= 0.90, maximize LCC_mean + 2*d1_mean - 0.5*isolated_mean",
        "selected_k_ghost": int(best_k),
        "scan_by_k": scan_results,
        "selected_test_rewired_deg_topology": _ghost_topology_summary(
            null_deg_preview, k=best_k, targets=test_targets_ref, p=world.p
        ),
        "selected_test_rewired_er_topology": _ghost_topology_summary(
            null_er_preview, k=best_k, targets=test_targets_ref, p=world.p
        ),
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


def _cond_z_raw_and_clipped_stats(
    diffusion: ConditionalWeightDiffusion,
    ghost: GhostGraph,
) -> dict[str, Any]:
    z = diffusion._conditioner.transform(ghost).astype(np.float64)
    abs_z = np.abs(z)
    clip_val = diffusion.config.cond_z_clip
    if clip_val is not None:
        z_clip = clip_val * np.tanh(z / clip_val)
    else:
        z_clip = z
    return {
        "raw_max_abs_cond_z": float(np.max(abs_z)),
        "raw_l2_norm": float(np.linalg.norm(z)),
        "clipped_max_abs_cond_z": float(np.max(np.abs(z_clip))),
        "clipped_l2_norm": float(np.linalg.norm(z_clip)),
    }


def _summarize_wd_eval_group(
    world_name: str,
    runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    ok_runs = [r for r in runs if r["isfinite"]]
    health_ok = [r["eval"]["representation_health"] for r in ok_runs if r["eval"]["representation_health"] is not None]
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
        "per_seed": list(runs),
    }
    if world_name in ("pendulum", "lorenz"):
        fin_eval = [r["eval"] for r in ok_runs if r["eval"]["finite"]]
        out["frozen_probe_r2"] = (
            _scalar_summary([float(e["frozen_probe_r2"]) for e in fin_eval]) if fin_eval else None
        )
        out["holdout_r2"] = (
            _scalar_summary([float(e["holdout_r2"]) for e in fin_eval]) if fin_eval else None
        )
        out["gt_cal"] = _scalar_summary([float(e["gt_cal"]) for e in fin_eval]) if fin_eval else None
    else:
        fin_eval = [r["eval"] for r in ok_runs if r["eval"]["finite"]]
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


def run_resolution(output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    params_a = int(sum(p.numel() for p in CanonicalMLPTrunk(_CANDIDATE_A_CFG).parameters()))
    params_b = int(sum(p.numel() for p in CanonicalMLPTrunk(_CANDIDATE_B_CFG).parameters()))
    if params_a != _EXPECTED_PARAMS_A or params_b != _EXPECTED_PARAMS_B:
        raise RuntimeError(
            f"Unexpected trunk param counts: A={params_a} (expected {_EXPECTED_PARAMS_A}), "
            f"B={params_b} (expected {_EXPECTED_PARAMS_B})."
        )

    # ------------------------------------------------------------------
    # Prepare Worlds & Strictly Disjoint Data Splits
    # ------------------------------------------------------------------
    p_world = PendulumWorld(params=PendulumParams(length=1.0), world_id="pendulum_L1p00")
    l_world = LorenzWorld(params=LorenzParams(rho=28.0), world_id="lorenz_rho28p00")
    m_world = ModularArithWorld(p=_MODULAR_P, operation="add")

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

    # Modular strict 4-way disjoint split at train_fraction = 0.5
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

    assert_disjoint_anchor_sets(
        {
            "train": m_train_a,
            "probe_train": m_probe_a,
            "eval": m_eval_a,
            "ghost_pool": m_ghost_pool_a,
        }
    )

    m_train_views, m_train_y = m_world.render_views(m_train_a), m_world.targets_for_anchors(m_train_a)
    m_probe_views, m_probe_y = m_world.render_views(m_probe_a), m_world.targets_for_anchors(m_probe_a)
    m_eval_views, m_eval_y = m_world.render_views(m_eval_a), m_world.targets_for_anchors(m_eval_a)

    probe_unique_classes = int(np.unique(m_probe_y).shape[0])
    if probe_unique_classes != _MODULAR_P:
        raise RuntimeError(
            f"Modular probe_train must contain all {_MODULAR_P} classes, got {probe_unique_classes}."
        )

    rng_geo = np.random.default_rng(4243)
    m_geo_ids = np.sort(rng_geo.choice(m_eval_a.anchor_ids, size=_MODULAR_N_GEO, replace=False)).astype(np.int64)
    m_geo_a = AnchorSet(world_id=m_world.world_id, anchor_ids=m_geo_ids, metadata={"split": "holdout_geo"})
    m_geo_views, m_geo_y = m_world.render_views(m_geo_a), m_world.targets_for_anchors(m_geo_a)
    m_geo_gt_s1 = m_world.ground_truth_chart(m_geo_a, k=_MODULAR_K_GEO)
    m_geo_gt_t2 = m_world.torus_ground_truth_chart(m_geo_a, k=_MODULAR_K_GEO)

    # ------------------------------------------------------------------
    # Task 2a: Modular Z_59 Grokking Search (Candidate A vs Candidate B)
    # ------------------------------------------------------------------
    print("[1/4] Task 2a: Modular Z_59 Grokking comparison (Candidate A (64,64),32 vs B (128,64),32)...", flush=True)
    cand_models: dict[str, list[CanonicalTrunkModel]] = {"A": [], "B": []}
    cand_ids: dict[str, list[str]] = {"A": [], "B": []}
    cand_records: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}

    for cname, cfg in (("A", _CANDIDATE_A_CFG), ("B", _CANDIDATE_B_CFG)):
        print(f"  Candidate {cname}: hidden_dims={cfg.hidden_dims}, latent_dim={cfg.latent_dim}", flush=True)
        for idx, seed_val in enumerate(_MODULAR_SEEDS):
            bid = f"modular_cand{cname}_p59_seed{idx:02d}"
            mod, meta = _train_modular_canonical_model(
                trunk_cfg=cfg,
                adapter_seed=_ADAPTER_SEED_MODULAR,
                train_inputs=np.asarray(m_train_views["onehot"].data, dtype=np.float32),
                train_targets=m_train_y,
                eval_inputs=np.asarray(m_eval_views["onehot"].data, dtype=np.float32),
                eval_targets=m_eval_y,
                num_classes=_MODULAR_P,
                seed=seed_val,
                steps=_MODULAR_STEPS,
                lr=_MODULAR_LR,
                betas=_MODULAR_BETAS,
                weight_decay=_MODULAR_WD,
                eval_every=_MODULAR_EVAL_EVERY,
            )
            metrics = _evaluate_modular_model(
                mod,
                bid,
                m_probe_views["onehot"],
                m_probe_y,
                m_eval_views["onehot"],
                m_eval_y,
                m_geo_views["onehot"],
                m_geo_y,
                m_geo_gt_s1,
                m_geo_gt_t2,
                p=_MODULAR_P,
                k_geo=_MODULAR_K_GEO,
                metric=_METRIC,
                n_perm_geo=80,
                seed=(33000 if cname == "A" else 34000) + idx * 17,
            )
            cand_models[cname].append(mod)
            cand_ids[cname].append(bid)
            cand_records[cname].append({"body_id": bid, "training": meta, "eval": metrics})
            print(
                f"    {bid}: val_acc={metrics['val_acc']:.4f}, t90={meta['time_to_grokking_90']}, "
                f"min_post={meta['min_post_t90_val_acc']}, probe_acc={metrics['frozen_probe_accuracy']:.4f}, "
                f"gt_s1_cal={metrics['gt_s1_cal']:.4f}, F_top5={metrics['fourier']['top5_energy_ratio']:.4f}, "
                f"L2={meta['final_trunk_weight_l2']:.2f} (init={meta['initial_trunk_weight_l2']:.2f}), "
                f"frozen={meta['adapter_frozen_verified']}, t={meta['elapsed_sec']:.1f}s",
                flush=True,
            )

    summary_a = _summarize_modular_candidate("candidate_A_64_64_32", _CANDIDATE_A_CFG, cand_records["A"])
    summary_b = _summarize_modular_candidate("candidate_B_128_64_32", _CANDIDATE_B_CFG, cand_records["B"])

    if summary_a["passes_all_gates"]:
        adopted_key = "A"
        adopted_cfg = _CANDIDATE_A_CFG
        adoption_decision = "adopt_candidate_A_64_64_32"
        go_pivot_note = "Candidate A passed all 3-seed Grokking gates; proceed to alignment/SVD/WD evaluation."
    elif summary_b["passes_all_gates"]:
        adopted_key = "B"
        adopted_cfg = _CANDIDATE_B_CFG
        adoption_decision = "adopt_candidate_B_128_64_32"
        go_pivot_note = "Candidate A failed a gate while Candidate B passed all 3-seed Grokking gates; adopted B."
    else:
        adopted_key = (
            "A"
            if float(summary_a["summary"]["val_acc"]["mean"]) >= float(summary_b["summary"]["val_acc"]["mean"])
            else "B"
        )
        adopted_cfg = _CANDIDATE_A_CFG if adopted_key == "A" else _CANDIDATE_B_CFG
        adoption_decision = "pivot_to_lora_recommended"
        go_pivot_note = (
            "Neither Candidate A nor B passed all 3-seed Grokking gates within 15,000 steps; "
            "report R-1 Pivot (LoRA trunk) recommendation."
        )

    print(f"  => Adoption decision: {adoption_decision} (using {adopted_key} for corpus diagnostics)", flush=True)

    # ------------------------------------------------------------------
    # Task 2b: Train Pendulum/Lorenz with Adopted Trunk, Align 9 Models & SVD Ceiling
    # ------------------------------------------------------------------
    print(f"[2/4] Task 2b: Training P/L with adopted trunk {adopted_cfg.hidden_dims}, aligning 9 models, SVD ceiling...", flush=True)
    p_models: list[CanonicalTrunkModel] = []
    l_models: list[CanonicalTrunkModel] = []
    p_ids: list[str] = []
    l_ids: list[str] = []
    p_records: list[dict[str, Any]] = []
    l_records: list[dict[str, Any]] = []

    for s_idx in range(3):
        bid = f"pendulum_L1p00_seed{s_idx:02d}"
        mod, meta = _train_continuous_canonical_model(
            trunk_cfg=adopted_cfg,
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
            f"  {bid}: R2={metrics['holdout_r2']:.5f}, probe_R2={metrics['frozen_probe_r2']:.5f}, "
            f"gt_cal={metrics['gt_cal']:.4f}, L2={meta['final_trunk_weight_l2']:.2f} "
            f"(init={meta['initial_trunk_weight_l2']:.2f}), frozen={meta['adapter_frozen_verified']}",
            flush=True,
        )

    for s_idx in range(3):
        bid = f"lorenz_rho28p00_seed{s_idx:02d}"
        mod, meta = _train_continuous_canonical_model(
            trunk_cfg=adopted_cfg,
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
            f"  {bid}: R2={metrics['holdout_r2']:.5f}, probe_R2={metrics['frozen_probe_r2']:.5f}, "
            f"gt_cal={metrics['gt_cal']:.4f}, L2={meta['final_trunk_weight_l2']:.2f} "
            f"(init={meta['initial_trunk_weight_l2']:.2f}), frozen={meta['adapter_frozen_verified']}",
            flush=True,
        )

    m_models = cand_models[adopted_key]
    m_ids = cand_ids[adopted_key]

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
        f"  Aligned 9 models: max_fwd_diff={align_report.max_forward_discrepancy:.3e}, "
        f"within_L2: {align_dict['before']['combined_within_l2']['mean']:.2f} -> "
        f"{align_dict['after']['combined_within_l2']['mean']:.2f}, "
        f"between_L2: {align_dict['before']['combined_between_l2']['mean']:.2f} -> "
        f"{align_dict['after']['combined_between_l2']['mean']:.2f}",
        flush=True,
    )

    ordered_entries: list[tuple[str, str, int, CanonicalTrunkModel]] = []
    for dname in ("pendulum", "lorenz", "modular"):
        for idx, (bid, mod) in enumerate(zip(ids_by_domain[dname], models_by_domain[dname])):
            ordered_entries.append((dname, bid, idx, mod))

    aligned_trunk_weights = np.stack(
        [entry[3].pack_trunk_weights() for entry in ordered_entries],
        axis=0,
    ).astype(np.float32)
    corpus_weight_l2s = np.linalg.norm(aligned_trunk_weights.astype(np.float64), axis=1)
    all_corpus_mean_l2 = float(np.mean(corpus_weight_l2s))
    per_domain_weight_l2 = {
        "pendulum": _scalar_summary(corpus_weight_l2s[0:3].tolist()),
        "lorenz": _scalar_summary(corpus_weight_l2s[3:6].tolist()),
        "modular": _scalar_summary(corpus_weight_l2s[6:9].tolist()),
        "all": _scalar_summary(corpus_weight_l2s.tolist()),
    }
    own_corpus_mean_l2 = {
        "pendulum": float(per_domain_weight_l2["pendulum"]["mean"]),
        "lorenz": float(per_domain_weight_l2["lorenz"]["mean"]),
        "modular": float(per_domain_weight_l2["modular"]["mean"]),
    }
    print(
        f"  Aligned trunk L2 means: P={own_corpus_mean_l2['pendulum']:.2f}, "
        f"L={own_corpus_mean_l2['lorenz']:.2f}, M={own_corpus_mean_l2['modular']:.2f}, "
        f"ALL={all_corpus_mean_l2:.2f}",
        flush=True,
    )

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
            f"  SVD d={d}: exp_var={entry['explained_variance_ratio']:.4f}, "
            f"mean_rel={entry['mean_rel_l2_error']:.4f} | "
            f"P_probe_R2={dom_metrics['pendulum']['frozen_probe_r2']['mean']:.4f}, "
            f"L_probe_R2={dom_metrics['lorenz']['frozen_probe_r2']['mean']:.4f}, "
            f"M_probe_acc={dom_metrics['modular']['frozen_probe_accuracy']['mean']:.4f}, "
            f"M_gt_s1={dom_metrics['modular']['gt_s1_cal']['mean']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Task 3a: Modular LOBO Ghost k_ghost Connectivity Scan
    # ------------------------------------------------------------------
    print("[3/4] Task 3a: Training LOBO teachers & scanning Modular k_ghost in (15, 25, 35, 45)...", flush=True)
    p_ghosts, p_test_ghost, p_ghost_diag = _train_continuous_lobo_teachers_and_ghosts(
        world=p_world, prefix="r1a2_pendulum", horizon_steps=1, seed_base=510000
    )
    l_ghosts, l_test_ghost, l_ghost_diag = _train_continuous_lobo_teachers_and_ghosts(
        world=l_world, prefix="r1a2_lorenz", horizon_steps=5, seed_base=520000
    )
    selected_k_ghost, m_ghosts, m_test_ghost, m_ghost_scan_diag = _scan_modular_lobo_ghosts(
        world=m_world,
        train_views=m_train_views,
        train_targets=m_train_y,
        eval_views=m_eval_views,
        eval_targets=m_eval_y,
        ghost_pool_anchors=m_ghost_pool_a,
        seed_base=530000,
        n_ghost=_MODULAR_GHOST_N,
        k_values=_MODULAR_K_SCAN,
        teacher_steps=6000,
    )
    print(f"  => Selected Modular k_ghost = {selected_k_ghost}", flush=True)

    # ------------------------------------------------------------------
    # Task 3b: Stabilized ConditionalWeightDiffusion Causal Pilot
    # ------------------------------------------------------------------
    print("[4/4] Task 3b: Fitting stabilized ConditionalWeightDiffusion (clip=10, LN=True, epochs=400, d=8)...", flush=True)
    corpus_ghosts = [*p_ghosts, *l_ghosts, *m_ghosts]
    test_ghosts = {"pendulum": p_test_ghost, "lorenz": l_test_ghost, "modular": m_test_ghost}
    swapped_target_map = {"pendulum": "lorenz", "lorenz": "modular", "modular": "pendulum"}
    world_names = ("pendulum", "lorenz", "modular")

    rewired_deg_ghosts = {
        d: make_rewired_null_ghost(g, seed=610000 + idx, mode="degree_preserving")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }
    rewired_er_ghosts = {
        d: make_rewired_null_ghost(g, seed=620000 + idx, mode="erdos_renyi")
        for idx, (d, g) in enumerate(test_ghosts.items())
    }

    cond_cfg = GhostConditionConfig()
    stab_cfg = WeightDiffusionConfig(
        latent_dim=8,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=35,
        epochs=400,
        batch_size=9,
        lr=2e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        grad_clip_norm=5.0,
        seed=90001,
        condition_config=cond_cfg,
        cond_z_clip=_COND_Z_CLIP,
        use_cond_layernorm=True,
    )
    diffusion = ConditionalWeightDiffusion(stab_cfg)
    t0_wd = time.perf_counter()
    wd_train_res = diffusion.fit(aligned_trunk_weights, corpus_ghosts)
    wd_train_elapsed = float(time.perf_counter() - t0_wd)
    if diffusion._conditioner.feature_dim != _EXPECTED_COND_DIM:
        raise RuntimeError(
            f"Expected default GhostConditioner feature_dim={_EXPECTED_COND_DIM}, "
            f"got {diffusion._conditioner.feature_dim}."
        )

    corpus_cond_mat = np.stack([diffusion._conditioner.transform(g) for g in corpus_ghosts], axis=0).astype(np.float64)
    corpus_max_abs_cond_z = float(np.max(np.abs(corpus_cond_mat)))

    # OFAT unstabilized control on the identical 9-trunk corpus & LOBO Ghosts (norm-inflation attribution).
    unstab_cfg = WeightDiffusionConfig(
        latent_dim=8,
        hidden_dim=128,
        n_blocks=3,
        diffusion_steps=35,
        epochs=400,
        batch_size=9,
        lr=2e-3,
        weight_decay=1e-4,
        cfg_dropout=0.15,
        guidance_scale=1.2,
        grad_clip_norm=5.0,
        seed=90001,
        condition_config=cond_cfg,
        cond_z_clip=None,
        use_cond_layernorm=False,
    )
    unstab_diff = ConditionalWeightDiffusion(unstab_cfg)
    unstab_train_res = unstab_diff.fit(aligned_trunk_weights, corpus_ghosts)
    sample_seeds = (0, 1, 2)

    unstab_norm_control: dict[str, Any] = {}
    for wname in world_names:
        swap_w = swapped_target_map[wname]
        w_ctrl: dict[str, Any] = {}
        for cname, c_ghost in (
            ("matched", test_ghosts[wname]),
            ("swapped", test_ghosts[swap_w]),
            ("rewired_deg", rewired_deg_ghosts[wname]),
            ("rewired_er", rewired_er_ghosts[wname]),
        ):
            norms = []
            ratios_own = []
            for s_val in sample_seeds:
                gw = unstab_diff.sample_weights(c_ghost, seed=91000 + s_val)
                wn = float(np.linalg.norm(gw.astype(np.float64)))
                norms.append(wn)
                ratios_own.append(wn / max(own_corpus_mean_l2[wname], _EPS))
            w_ctrl[cname] = {
                "weight_l2_norm_mean": float(np.mean(norms)),
                "weight_l2_ratio_to_own_corpus_mean": float(np.mean(ratios_own)),
            }
        unstab_norm_control[wname] = w_ctrl

    # Full stabilized causal pilot across 3 worlds x 5 conditions (3 noise seeds each).
    cond_z_summary: dict[str, Any] = {}
    global_raw_max_z = 0.0
    causal_pilot: dict[str, Any] = {}

    for wname in world_names:
        swap_w = swapped_target_map[wname]
        tmpl = models_by_domain[wname][0]
        cond_map = {
            "matched": test_ghosts[wname],
            "swapped": test_ghosts[swap_w],
            "rewired_deg": rewired_deg_ghosts[wname],
            "rewired_er": rewired_er_ghosts[wname],
        }
        cond_z_summary[wname] = {}
        world_res: dict[str, Any] = {
            "swapped_source_world": swap_w,
            "own_corpus_trunk_l2_mean": own_corpus_mean_l2[wname],
            "all_corpus_trunk_l2_mean": all_corpus_mean_l2,
            "evaluation_head_note": "frozen_probe_* and gt_* depend only on trunk latent; holdout_r2/val_acc use template output_head",
            "conditions": {},
        }

        # Baseline condition: random_init (3 untrained trunks with identical frozen adapter/head).
        rand_runs: list[dict[str, Any]] = []
        for s_val in sample_seeds:
            rand_m = _build_random_init_model(tmpl, seed=92000 + s_val)
            flat_r = rand_m.pack_trunk_weights().astype(np.float64)
            wn = float(np.linalg.norm(flat_r))
            if wname == "pendulum":
                ev = _evaluate_continuous_model(
                    rand_m, f"rand_{wname}_s{s_val}", p_probe_v, p_probe_y, p_eval_v, p_eval_y, p_eval_gt,
                    k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=71000 + s_val * 19,
                )
            elif wname == "lorenz":
                ev = _evaluate_continuous_model(
                    rand_m, f"rand_{wname}_s{s_val}", l_probe_v, l_probe_y, l_eval_v, l_eval_y, l_eval_gt,
                    k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=72000 + s_val * 19,
                )
            else:
                ev = _evaluate_modular_model(
                    rand_m, f"rand_{wname}_s{s_val}", m_probe_views["onehot"], m_probe_y,
                    m_eval_views["onehot"], m_eval_y, m_geo_views["onehot"], m_geo_y,
                    m_geo_gt_s1, m_geo_gt_t2,
                    p=_MODULAR_P, k_geo=_MODULAR_K_GEO, metric=_METRIC, n_perm_geo=60,
                    seed=73000 + s_val * 19,
                )
            rand_runs.append(
                {
                    "sample_seed": int(s_val),
                    "isfinite": bool(ev["finite"]),
                    "raw_max_abs_cond_z": None,
                    "clipped_max_abs_cond_z": None,
                    "weight_l2_norm": wn,
                    "weight_l2_ratio_to_own_corpus_mean": float(wn / max(own_corpus_mean_l2[wname], _EPS)),
                    "weight_l2_ratio_to_all_corpus_mean": float(wn / max(all_corpus_mean_l2, _EPS)),
                    "eval": ev,
                }
            )
        world_res["conditions"]["random_init"] = _summarize_wd_eval_group(wname, rand_runs)

        # Diffusion conditions: matched, swapped, rewired_deg, rewired_er.
        for cname, c_ghost in cond_map.items():
            z_stats = _cond_z_raw_and_clipped_stats(diffusion, c_ghost)
            cond_z_summary[wname][cname] = z_stats
            global_raw_max_z = max(global_raw_max_z, float(z_stats["raw_max_abs_cond_z"]))

            runs: list[dict[str, Any]] = []
            for s_val in sample_seeds:
                try:
                    gen_w = diffusion.sample_weights(c_ghost, seed=91000 + s_val)
                except ValueError as exc:
                    runs.append(
                        {
                            "sample_seed": int(s_val),
                            "isfinite": False,
                            "error": str(exc),
                            "raw_max_abs_cond_z": z_stats["raw_max_abs_cond_z"],
                            "clipped_max_abs_cond_z": z_stats["clipped_max_abs_cond_z"],
                            "eval": {"finite": False, "representation_health": None},
                        }
                    )
                    continue

                wn = float(np.linalg.norm(gen_w.astype(np.float64)))
                recon_m = _clone_model_with_trunk_weights(tmpl, gen_w)
                if wname == "pendulum":
                    ev = _evaluate_continuous_model(
                        recon_m, f"wd_{wname}_{cname}_s{s_val}", p_probe_v, p_probe_y,
                        p_eval_v, p_eval_y, p_eval_gt,
                        k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=74000 + s_val * 19,
                    )
                elif wname == "lorenz":
                    ev = _evaluate_continuous_model(
                        recon_m, f"wd_{wname}_{cname}_s{s_val}", l_probe_v, l_probe_y,
                        l_eval_v, l_eval_y, l_eval_gt,
                        k=_CONT_K, metric=_METRIC, n_perm_eval=60, seed=75000 + s_val * 19,
                    )
                else:
                    ev = _evaluate_modular_model(
                        recon_m, f"wd_{wname}_{cname}_s{s_val}", m_probe_views["onehot"], m_probe_y,
                        m_eval_views["onehot"], m_eval_y, m_geo_views["onehot"], m_geo_y,
                        m_geo_gt_s1, m_geo_gt_t2,
                        p=_MODULAR_P, k_geo=_MODULAR_K_GEO, metric=_METRIC, n_perm_geo=60,
                        seed=76000 + s_val * 19,
                    )
                runs.append(
                    {
                        "sample_seed": int(s_val),
                        "isfinite": bool(ev["finite"]),
                        "raw_max_abs_cond_z": z_stats["raw_max_abs_cond_z"],
                        "clipped_max_abs_cond_z": z_stats["clipped_max_abs_cond_z"],
                        "weight_l2_norm": wn,
                        "weight_l2_ratio_to_own_corpus_mean": float(wn / max(own_corpus_mean_l2[wname], _EPS)),
                        "weight_l2_ratio_to_all_corpus_mean": float(wn / max(all_corpus_mean_l2, _EPS)),
                        "eval": ev,
                    }
                )
            world_res["conditions"][cname] = _summarize_wd_eval_group(wname, runs)

        causal_pilot[wname] = world_res
        for cname in ("random_init", "matched", "swapped", "rewired_deg", "rewired_er"):
            g = world_res["conditions"][cname]
            ratio_own = g["weight_l2_ratio_to_own_corpus_mean"]["mean"] if g["weight_l2_ratio_to_own_corpus_mean"] else float("nan")
            if wname in ("pendulum", "lorenz"):
                pr = g["frozen_probe_r2"]["mean"] if g["frozen_probe_r2"] else float("nan")
                gt = g["gt_cal"]["mean"] if g["gt_cal"] else float("nan")
                metric_str = f"probe_R2={pr:.4f}, gt_cal={gt:.4f}"
            else:
                pr = g["frozen_probe_accuracy"]["mean"] if g["frozen_probe_accuracy"] else float("nan")
                gt = g["gt_s1_cal"]["mean"] if g["gt_s1_cal"] else float("nan")
                metric_str = f"probe_acc={pr:.4f}, gt_s1_cal={gt:.4f}"
            z_raw_str = (
                f"{cond_z_summary[wname][cname]['raw_max_abs_cond_z']:.2f}"
                if cname != "random_init"
                else "N/A"
            )
            print(
                f"  WD[{wname}/{cname}]: ok={g['n_ok']}/{g['n_seeds']}, raw|z|={z_raw_str}, "
                f"norm_ratio_own={ratio_own:.2f}x, {metric_str}, collapsed={g['any_collapsed']}",
                flush=True,
            )

    total_elapsed = float(time.perf_counter() - t_start)

    payload: dict[str, Any] = {
        "schema_version": "r1a2_resolution_diagnostics_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_sec": total_elapsed,
        "adoption": {
            "decision": adoption_decision,
            "adopted_candidate_key": adopted_key,
            "adopted_trunk_config": adopted_cfg.to_dict(),
            "adopted_trunk_param_count": int(params_a if adopted_key == "A" else params_b),
            "note": go_pivot_note,
            "gate_thresholds": {
                "val_acc_min": 0.95,
                "frozen_probe_accuracy_min": 0.80,
                "fourier_top5_min": 0.70,
                "all_three_seeds_required": True,
            },
        },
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
                "probe_train_unique_classes": probe_unique_classes,
                "n_eval": int(m_eval_a.n_anchors),
                "n_holdout_geo": int(m_geo_a.n_anchors),
                "k_geo": _MODULAR_K_GEO,
                "n_ghost_pool": int(m_ghost_pool_a.n_anchors),
                "ghost_n": _MODULAR_GHOST_N,
                "selected_ghost_k": int(selected_k_ghost),
                "disjoint_anchor_sets_verified": True,
                "adapter_seed": _ADAPTER_SEED_MODULAR,
                "use_input_norm": False,
                "use_target_norm": False,
            },
        },
        "task2_modular_grokking_search": {
            "candidate_A": summary_a,
            "candidate_B": summary_b,
        },
        "task2_continuous_models_adopted_trunk": {
            "pendulum": {
                "models": p_records,
                "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in p_records),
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
                "all_adapters_frozen_verified": all(bool(r["training"]["adapter_frozen_verified"]) for r in l_records),
                "summary": {
                    "holdout_r2": _scalar_summary([float(r["eval"]["holdout_r2"]) for r in l_records]),
                    "frozen_probe_r2": _scalar_summary([float(r["eval"]["frozen_probe_r2"]) for r in l_records]),
                    "gt_cal": _scalar_summary([float(r["eval"]["gt_cal"]) for r in l_records]),
                    "final_trunk_weight_l2": _scalar_summary([float(r["training"]["final_trunk_weight_l2"]) for r in l_records]),
                    "initial_trunk_weight_l2": _scalar_summary([float(r["training"]["initial_trunk_weight_l2"]) for r in l_records]),
                },
            },
        },
        "task2_alignment_diagnostics": {
            **align_dict,
            "aligned_trunk_weight_l2_by_domain": per_domain_weight_l2,
        },
        "task2_svd_recon_ceiling": svd_ceiling_out,
        "task3_lobo_ghosts": {
            "pendulum": p_ghost_diag,
            "lorenz": l_ghost_diag,
            "modular_k_scan": m_ghost_scan_diag,
        },
        "task3_stabilized_weight_diffusion": {
            "config": stab_cfg.to_dict(),
            "conditioner_feature_dim": int(diffusion._conditioner.feature_dim),
            "corpus_max_abs_cond_z": corpus_max_abs_cond_z,
            "global_test_and_null_raw_max_abs_cond_z": global_raw_max_z,
            "cond_z_summary": cond_z_summary,
            "train_elapsed_sec": wd_train_elapsed,
            "train_result": wd_train_res.to_dict(),
            "causal_pilot": causal_pilot,
            "unstabilized_ofat_norm_control": {
                "config": unstab_cfg.to_dict(),
                "initial_loss": float(unstab_train_res.initial_loss),
                "final_loss": float(unstab_train_res.final_loss),
                "by_world": unstab_norm_control,
            },
        },
    }

    out_path = output_dir / "r1a2_resolution_diagnostics.json"
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved diagnostics to {out_path} (total={total_elapsed:.1f}s)", flush=True)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Batch R1-A.2 resolution diagnostics.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/exp09_unified_3world_wd"),
        help="Directory for r1a2_resolution_diagnostics.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_resolution(args.output_dir)
