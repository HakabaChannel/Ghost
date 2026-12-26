"""Phase U-3A Pilot (P-1): Fixed-Basis LoRA Trunk Expressivity & Scale-Symmetry across 5 Universes.

Evaluates a single shared frozen ``CanonicalTransformerBackbone`` + ``FixedBasisLoRATrunk``
(``rank in {8, 16}``) across all 5 Project Ghost universes:
  1. Pendulum (3D numeric, L=1)
  2. Lorenz (3D numeric, L=1)
  3. Maze (60D symbolic, L=1)
  4. Modular Z_59 addition ((a, b), L=2, Grokking + Fourier F_top5)
  5. Dyck-2 stack tracking (L=20 sequence)

Also audits cross-domain LoRA B L2 scale balance under ``coord_zscore`` vs
``norm_decoupled_group``, auto-rank SVD (>=95% variance) reconstruction retention
across all 5 universes, and a mini ``ConditionalWeightDiffusion`` (``u3_preset``) +
4-step Reflow distillation smoke test.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ghost.core import (
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    assert_disjoint_anchor_sets,
    build_local_chart,
    calibrate_pair,
)
from ghost.genesis.canonical_corpus import build_frozen_orthogonal_input_adapter
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
    SequenceInputAdapter,
)
from ghost.genesis.probe import (
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
)
from ghost.genesis.weight_codec import OutputHead
from ghost.genesis.weight_diffusion import ConditionalWeightDiffusion, WeightDiffusionConfig
from ghost.runtime.device import (
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)
from ghost.worlds import (
    DyckParams,
    DyckWorld,
    LorenzWorld,
    MazeWorld,
    ModularArithWorld,
    PendulumWorld,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_UNIVERSE_ORDER: tuple[str, ...] = ("pendulum", "lorenz", "maze", "modular", "dyck")
_BACKBONE_CFG = CanonicalBackboneConfig(
    d_model=64,
    nhead=4,
    dim_feedforward=192,
    n_blocks=3,
    latent_dim=32,
    n_loops=1,
    activation="gelu",
)


@dataclass(frozen=True)
class UniverseSplits:
    world_id: str
    train_anchors: AnchorSet
    probe_anchors: AnchorSet
    eval_anchors: AnchorSet
    ghost_anchors: AnchorSet
    x_train: np.ndarray
    y_train: np.ndarray
    x_probe: np.ndarray
    y_probe: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    x_ghost: np.ndarray
    gt_ghost_chart: Any
    extra: dict[str, Any]


def _partition_anchor_set(
    anchors: AnchorSet,
    sizes: dict[str, int],
    seed: int,
) -> dict[str, AnchorSet]:
    total_needed = sum(sizes.values())
    all_ids = anchors.anchor_ids
    n_all = int(all_ids.shape[0])
    if total_needed > n_all:
        raise ValueError(
            f"Requested {total_needed} anchors across splits, but only {n_all} available."
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_all)
    out: dict[str, AnchorSet] = {}
    cursor = 0
    for name, count in sizes.items():
        raw_idx = perm[cursor : cursor + count]
        sorted_pos = raw_idx[np.argsort(all_ids[raw_idx])]
        chosen_ids = all_ids[sorted_pos]
        sliced_meta: dict[str, Any] = {}
        for mk, mv in anchors.metadata.items():
            if isinstance(mv, np.ndarray) and mv.ndim >= 1 and int(mv.shape[0]) == n_all:
                sliced_meta[mk] = mv[sorted_pos].copy()
            else:
                sliced_meta[mk] = mv
        out[name] = AnchorSet(
            world_id=anchors.world_id,
            anchor_ids=chosen_ids,
            metadata=sliced_meta,
        )
        cursor += count
    assert_disjoint_anchor_sets(out)
    return out


def _build_pendulum_splits(seed: int) -> UniverseSplits:
    world = PendulumWorld()
    pool = world.sample_anchors(2000, seed=seed + 10)
    splits = _partition_anchor_set(
        pool,
        {"train": 1200, "probe_train": 300, "eval": 300, "ghost_pool": 160},
        seed=seed + 11,
    )
    x_tr = world.render_views(splits["train"])["numeric"].data.astype(np.float32)
    y_tr = world.render_targets(splits["train"])["next_state"].astype(np.float32)
    x_pr = world.render_views(splits["probe_train"])["numeric"].data.astype(np.float32)
    y_pr = world.render_targets(splits["probe_train"])["next_state"].astype(np.float32)
    x_ev = world.render_views(splits["eval"])["numeric"].data.astype(np.float32)
    y_ev = world.render_targets(splits["eval"])["next_state"].astype(np.float32)
    x_gh = world.render_views(splits["ghost_pool"])["numeric"].data.astype(np.float32)
    gt_chart = world.ground_truth_chart(splits["ghost_pool"], k=10)
    return UniverseSplits(
        world_id=world.world_id,
        train_anchors=splits["train"],
        probe_anchors=splits["probe_train"],
        eval_anchors=splits["eval"],
        ghost_anchors=splits["ghost_pool"],
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        x_ghost=x_gh,
        gt_ghost_chart=gt_chart,
        extra={"input_dim": 3, "output_dim": 3, "task_type": "regression"},
    )


def _build_lorenz_splits(seed: int) -> UniverseSplits:
    world = LorenzWorld()
    pool = world.sample_anchors(2000, seed=seed + 20)
    splits = _partition_anchor_set(
        pool,
        {"train": 1200, "probe_train": 300, "eval": 300, "ghost_pool": 160},
        seed=seed + 21,
    )
    x_tr = world.render_views(splits["train"])["numeric"].data.astype(np.float32)
    y_tr = world.render_targets(splits["train"])["next_state"].astype(np.float32)
    x_pr = world.render_views(splits["probe_train"])["numeric"].data.astype(np.float32)
    y_pr = world.render_targets(splits["probe_train"])["next_state"].astype(np.float32)
    x_ev = world.render_views(splits["eval"])["numeric"].data.astype(np.float32)
    y_ev = world.render_targets(splits["eval"])["next_state"].astype(np.float32)
    x_gh = world.render_views(splits["ghost_pool"])["numeric"].data.astype(np.float32)
    gt_chart = world.ground_truth_chart(splits["ghost_pool"], k=10)
    return UniverseSplits(
        world_id=world.world_id,
        train_anchors=splits["train"],
        probe_anchors=splits["probe_train"],
        eval_anchors=splits["eval"],
        ghost_anchors=splits["ghost_pool"],
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        x_ghost=x_gh,
        gt_ghost_chart=gt_chart,
        extra={"input_dim": 3, "output_dim": 3, "task_type": "regression"},
    )


def _build_maze_splits(seed: int) -> UniverseSplits:
    world = MazeWorld()
    splits = world.sample_disjoint_splits(
        {"train": 560, "probe_train": 150, "eval": 150, "ghost_pool": 140},
        seed=seed + 30,
    )
    assert_disjoint_anchor_sets(splits)
    x_tr = world.render_views(splits["train"])["symbolic"].data.astype(np.float32)
    y_tr = world.render_targets(splits["train"])["landmark_distances"].astype(np.float32)
    x_pr = world.render_views(splits["probe_train"])["symbolic"].data.astype(np.float32)
    y_pr = world.render_targets(splits["probe_train"])["landmark_distances"].astype(np.float32)
    x_ev = world.render_views(splits["eval"])["symbolic"].data.astype(np.float32)
    y_ev = world.render_targets(splits["eval"])["landmark_distances"].astype(np.float32)
    x_gh = world.render_views(splits["ghost_pool"])["symbolic"].data.astype(np.float32)
    gt_chart = world.ground_truth_chart(splits["ghost_pool"], k=10)
    return UniverseSplits(
        world_id=world.world_id,
        train_anchors=splits["train"],
        probe_anchors=splits["probe_train"],
        eval_anchors=splits["eval"],
        ghost_anchors=splits["ghost_pool"],
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        x_ghost=x_gh,
        gt_ghost_chart=gt_chart,
        extra={"input_dim": 60, "output_dim": 8, "task_type": "regression"},
    )


def _build_modular_splits(seed: int) -> UniverseSplits:
    p = 59
    world = ModularArithWorld(p=p, operation="add")
    all_anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.arange(world.n_total_pairs, dtype=np.int64),
    )
    splits = _partition_anchor_set(
        all_anchors,
        {"train": 2200, "probe_train": 450, "eval": 450, "ghost_pool": 200},
        seed=seed + 40,
    )
    x_tr = world.render_views(splits["train"])["tokens"].data.astype(np.int64)
    y_tr = world.targets_for_anchors(splits["train"]).astype(np.int64)
    x_pr = world.render_views(splits["probe_train"])["tokens"].data.astype(np.int64)
    y_pr = world.targets_for_anchors(splits["probe_train"]).astype(np.int64)
    x_ev = world.render_views(splits["eval"])["tokens"].data.astype(np.int64)
    y_ev = world.targets_for_anchors(splits["eval"]).astype(np.int64)
    x_gh = world.render_views(splits["ghost_pool"])["tokens"].data.astype(np.int64)
    gt_chart = world.ground_truth_chart(splits["ghost_pool"], k=10)

    # Full p x p grid for exact 2D DFT F_top5 measurement.
    grid_a, grid_b = np.meshgrid(np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij")
    full_grid = np.stack([grid_a.reshape(-1), grid_b.reshape(-1)], axis=1)
    return UniverseSplits(
        world_id=world.world_id,
        train_anchors=splits["train"],
        probe_anchors=splits["probe_train"],
        eval_anchors=splits["eval"],
        ghost_anchors=splits["ghost_pool"],
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        x_ghost=x_gh,
        gt_ghost_chart=gt_chart,
        extra={
            "p": p,
            "vocab_size": p,
            "seq_len": 2,
            "output_dim": p,
            "task_type": "classification",
            "full_grid": full_grid,
        },
    )


def _build_dyck_splits(seed: int) -> UniverseSplits:
    # Note: DyckParams enforces |V(k, D)| >= 200; for k=2, D=6 yields 127 states (<200),
    # so D=7 (|V(2, 7)|=255, the smallest valid k=2 depth) is used and recorded explicitly.
    params = DyckParams(
        mode="dyck_stack",
        n_types=2,
        max_depth=7,
        seq_len=20,
        world_seed=42,
        pool_size=3280,
        max_k=4,
        max_depth_slots=8,
    )
    world = DyckWorld(params)
    splits = world.sample_disjoint_splits(
        {"train": 1800, "probe_train": 450, "eval": 450, "ghost_pool": 200},
        seed=seed + 50,
    )
    assert_disjoint_anchor_sets(splits)
    x_tr = world.get_tokens(splits["train"]).astype(np.int64)
    y_tr = world.render_targets(splits["train"])["stack_slots"].astype(np.int64)
    x_pr = world.get_tokens(splits["probe_train"]).astype(np.int64)
    y_pr = world.render_targets(splits["probe_train"])["stack_slots"].astype(np.int64)
    x_ev = world.get_tokens(splits["eval"]).astype(np.int64)
    y_ev = world.render_targets(splits["eval"])["stack_slots"].astype(np.int64)
    x_gh = world.get_tokens(splits["ghost_pool"]).astype(np.int64)
    gt_chart = world.ground_truth_chart(splits["ghost_pool"], k=10)
    return UniverseSplits(
        world_id=world.world_id,
        train_anchors=splits["train"],
        probe_anchors=splits["probe_train"],
        eval_anchors=splits["eval"],
        ghost_anchors=splits["ghost_pool"],
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        x_ghost=x_gh,
        gt_ghost_chart=gt_chart,
        extra={
            "n_types": 2,
            "max_depth": 7,
            "requested_max_depth_note": "DyckParams enforces |V(k,D)|>=200; k=2,D=6 has 127<200 so minimum valid k=2 depth D=7 (255 states) is used.",
            "vocab_size": 9,
            "seq_len": 20,
            "n_slots": int(y_tr.shape[1]),
            "n_slot_classes": 3,
            "output_dim": int(y_tr.shape[1]) * 3,
            "task_type": "dyck_multislot",
        },
    )


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_modular_f_top5(model: LoRATrunkModel, full_grid: np.ndarray, p: int, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(full_grid).to(device=device)
        logits = to_fp32_cpu_numpy(model(x_t), name="modular_grid_logits")
    grid_logits = logits.reshape(p, p, p).astype(np.float64)
    centered = grid_logits - np.mean(grid_logits, axis=(0, 1), keepdims=True)
    fft2 = np.fft.fft2(centered, axes=(0, 1))
    power = np.sum(np.abs(fft2) ** 2, axis=2)  # (p, p)
    power[0, 0] = 0.0
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        return 0.0
    # Diagonal conjugate frequency pairs (k, k) & (p-k, p-k) for k = 1..(p-1)//2.
    half = (p - 1) // 2
    diag_pair_energies = np.array(
        [float(power[k, k] + power[p - k, p - k]) for k in range(1, half + 1)],
        dtype=np.float64,
    )
    top5 = float(np.sum(np.sort(diag_pair_energies)[-5:]))
    return float(np.clip(top5 / total_energy, 0.0, 1.0))


def _compute_dyck_metrics(
    logits_flat: np.ndarray,
    y_slots: np.ndarray,
    n_slots: int,
    n_classes: int,
) -> tuple[float, float]:
    preds = np.argmax(logits_flat.reshape(-1, n_slots, n_classes), axis=2)
    slot_acc = float(np.mean(preds == y_slots))
    exact_match = float(np.mean(np.all(preds == y_slots, axis=1)))
    return exact_match, slot_acc


def _evaluate_dyck_probe(
    z_probe: np.ndarray,
    y_probe: np.ndarray,
    z_eval: np.ndarray,
    y_eval: np.ndarray,
    n_slots: int,
    n_classes: int,
    ridge_alpha: float = 1e-2,
) -> tuple[float, float]:
    # Fit one non-leaking ridge one-hot probe per stack slot strictly on probe_train.
    x_tr = z_probe.astype(np.float64)
    x_ev = z_eval.astype(np.float64)
    x_mean = np.mean(x_tr, axis=0, keepdims=True)
    xc_tr = x_tr - x_mean
    xc_ev = x_ev - x_mean
    reg_gram = xc_tr.T @ xc_tr + ridge_alpha * np.eye(xc_tr.shape[1], dtype=np.float64)

    eye_c = np.eye(n_classes, dtype=np.float64)
    pred_slots = np.empty_like(y_eval)
    for slot_idx in range(n_slots):
        y_oh = eye_c[y_probe[:, slot_idx]]
        y_mean = np.mean(y_oh, axis=0, keepdims=True)
        yc = y_oh - y_mean
        try:
            w = np.linalg.solve(reg_gram, xc_tr.T @ yc)
        except np.linalg.LinAlgError:
            w, _, _, _ = np.linalg.lstsq(reg_gram, xc_tr.T @ yc, rcond=None)
        scores = xc_ev @ w + y_mean
        pred_slots[:, slot_idx] = np.argmax(scores, axis=1)

    slot_acc = float(np.mean(pred_slots == y_eval))
    exact_match = float(np.mean(np.all(pred_slots == y_eval, axis=1)))
    return exact_match, slot_acc


def _build_ghost_graph_from_latent(
    world_id: str,
    body_id: str,
    ghost_anchors: AnchorSet,
    z_ghost: np.ndarray,
    gt_chart: Any,
    seed: int,
) -> GhostGraph:
    bundle = EmbeddingBundle(
        body_id=body_id,
        layer_name="latent",
        anchor_ids=ghost_anchors.anchor_ids,
        embeddings=z_ghost.astype(np.float32),
    )
    chart = build_local_chart(bundle, k=10, metric="cosine")
    cal = calibrate_pair(chart, gt_chart, n_permutations=40, seed=seed)

    # Build symmetric undirected graph from kNN chart (always connected/non-empty).
    edge_map: dict[tuple[int, int], list[float]] = {}
    n_nodes = chart.neighbors.shape[0]
    for i in range(n_nodes):
        for j_raw, w_raw in zip(chart.neighbors[i], chart.weights[i]):
            j = int(j_raw)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            edge_map.setdefault((a, b), []).append(float(max(w_raw, 1e-4)))

    sorted_edges = sorted(edge_map.keys())
    adj = np.asarray(sorted_edges, dtype=np.int64)
    ew = np.asarray([float(np.mean(edge_map[e])) for e in sorted_edges], dtype=np.float32)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=ghost_anchors.anchor_ids,
        source_ids=(body_id,),
        adjacency_indices=adj,
        edge_weights=ew,
        null_baseline_mean=float(cal.null_mean),
        null_baseline_std=float(max(cal.null_std, 1e-6)),
        calibrated_alignment_score=float(cal.calibrated_score),
    )


def _snapshot_frozen_state(model: LoRATrunkModel) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    frozen_params = {
        k: p.detach().cpu().clone()
        for k, p in model.named_parameters()
        if not p.requires_grad
    }
    buffers = {k: b.detach().cpu().clone() for k, b in model.named_buffers()}
    return frozen_params, buffers


def _verify_frozen_invariance(
    model: LoRATrunkModel,
    frozen_before: dict[str, torch.Tensor],
    buffers_before: dict[str, torch.Tensor],
) -> tuple[float, float]:
    adapter_max = 0.0
    backbone_max = 0.0
    cur_params = dict(model.named_parameters())
    for k, old_t in frozen_before.items():
        diff = float(torch.max(torch.abs(cur_params[k].detach().cpu() - old_t)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    cur_bufs = dict(model.named_buffers())
    for k, old_b in buffers_before.items():
        diff = float(torch.max(torch.abs(cur_bufs[k].detach().cpu() - old_b)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    return adapter_max, backbone_max


def _extract_latent(model: LoRATrunkModel, x_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=device)
            _, feats = model.forward_with_features(xb)
            chunks.append(to_fp32_cpu_numpy(feats["latent"], name="latent"))
    return np.concatenate(chunks, axis=0)


def _predict_all(model: LoRATrunkModel, x_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=device)
            out = model(xb)
            chunks.append(to_fp32_cpu_numpy(out, name="pred"))
    return np.concatenate(chunks, axis=0)


def _build_model_for_universe(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    seed: int,
) -> LoRATrunkModel:
    d_model = lora_cfg.backbone_config.d_model
    latent_dim = lora_cfg.backbone_config.latent_dim
    trunk = FixedBasisLoRATrunk(lora_cfg)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 97 + _UNIVERSE_ORDER.index(universe) * 13 + 7)
        if universe in ("pendulum", "lorenz", "maze"):
            in_dim = int(splits.extra["input_dim"])
            out_dim = int(splits.extra["output_dim"])
            adapter_seed = 200 + _UNIVERSE_ORDER.index(universe)
            adapter = build_frozen_orthogonal_input_adapter(
                in_dim,
                d_model,
                seed=adapter_seed,
                use_input_norm=True,
            )
            x_mean = np.mean(splits.x_train, axis=0)
            x_std = np.std(splits.x_train, axis=0, ddof=0)
            x_std = np.where(x_std < 1e-6, 1.0, x_std)
            adapter.set_input_stats(x_mean, x_std)

            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=out_dim,
                task_type="regression",
                use_target_norm=True,
            )
            y_mean = np.mean(splits.y_train, axis=0)
            y_std = np.std(splits.y_train, axis=0, ddof=0)
            y_std = np.where(y_std < 1e-6, 1.0, y_std)
            head.set_target_stats(y_mean, y_std)
            return LoRATrunkModel(adapter, trunk, head)

        if universe == "modular":
            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=203,
                pos_scale=0.25,
            )
            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=int(splits.extra["output_dim"]),
                task_type="classification",
                use_target_norm=False,
            )
            return LoRATrunkModel(adapter, trunk, head)

        if universe == "dyck":
            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=204,
                pos_scale=0.25,
            )
            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=int(splits.extra["output_dim"]),
                task_type="classification",
                use_target_norm=False,
            )
            return LoRATrunkModel(adapter, trunk, head)

    raise ValueError(f"Unknown universe: {universe!r}")


def _evaluate_model_primary_metric(
    universe: str,
    model: LoRATrunkModel,
    splits: UniverseSplits,
    device: torch.device,
) -> dict[str, float]:
    preds = _predict_all(model, splits.x_eval, device)
    if universe in ("pendulum", "lorenz", "maze"):
        return {"val_r2": _compute_r2(splits.y_eval, preds)}
    if universe == "modular":
        acc = float(np.mean(np.argmax(preds, axis=1) == splits.y_eval))
        return {"val_acc": acc}
    if universe == "dyck":
        em, sa = _compute_dyck_metrics(
            preds,
            splits.y_eval,
            int(splits.extra["n_slots"]),
            int(splits.extra["n_slot_classes"]),
        )
        return {"exact_match": em, "slot_acc": sa}
    raise ValueError(f"Unknown universe: {universe!r}")


def _train_single_universe(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    *,
    seed: int,
    quick: bool,
    runtime: ResolvedRuntime,
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]]:
    t_start = time.perf_counter()
    torch_gen, _ = seed_runtime(seed * 1000 + _UNIVERSE_ORDER.index(universe) * 31 + lora_cfg.rank)

    model = _build_model_for_universe(universe, splits, lora_cfg, seed=seed)
    model = model.to(device=runtime.device)
    init_lora_vec = model.pack_trunk_weights()
    init_lora_l2 = float(np.linalg.norm(init_lora_vec))
    ref_fp = model.trunk.backbone_fingerprint_sha256()
    frozen_before, buffers_before = _snapshot_frozen_state(model)

    # Random-init baseline evaluation (Oracle > Random sanity check, P-1).
    rand_metrics = _evaluate_model_primary_metric(universe, model, splits, runtime.device)

    # Optimizer & schedule configuration (unified AdamW family with all defaults persisted).
    betas = (0.9, 0.98)
    eps = 1e-8
    hold_epochs = 0
    if universe in ("pendulum", "lorenz"):
        lr = 4e-3
        eta_min = lr * 0.05
        weight_decay = 1e-2
        epochs = 30 if quick else 100
        batch_size = 128
        sched_name = "CosineAnnealingLR"
    elif universe == "maze":
        lr = 4e-3
        eta_min = lr * 0.05
        weight_decay = 1e-2
        epochs = 35 if quick else 120
        batch_size = 128
        sched_name = "CosineAnnealingLR"
    elif universe == "modular":
        lr = 6e-3
        eta_min = 2e-4
        weight_decay = 1.5
        hold_epochs = 40 if quick else 480
        cool_epochs = 15 if quick else 160
        epochs = hold_epochs + cool_epochs
        batch_size = 256
        sched_name = "HoldThenCosineCooldown"
    else:  # dyck
        lr = 5e-3
        eta_min = 2e-4
        weight_decay = 1e-2
        epochs = 20 if quick else 100
        batch_size = 256
        sched_name = "CosineAnnealingLR"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=eta_min)
        if sched_name == "CosineAnnealingLR"
        else None
    )

    x_tr_t = torch.from_numpy(splits.x_train).to(device=runtime.device)
    y_tr_t = torch.from_numpy(splits.y_train).to(device=runtime.device)
    if universe in ("pendulum", "lorenz", "maze"):
        y_mean_t = model.output_head.target_mean.to(device=runtime.device)
        y_std_t = model.output_head.target_std.to(device=runtime.device)
        y_tr_norm_t = (y_tr_t - y_mean_t) / y_std_t
    else:
        y_tr_norm_t = y_tr_t

    n_train = int(x_tr_t.shape[0])
    eff_bs = min(batch_size, n_train)

    # Grokking dense grid telemetry for Modular Z_59.
    eval_interval = 10 if quick else 20
    t90: int | None = None
    peak_val_acc = 0.0
    min_post_t90_val_acc: float | None = None
    val_acc_curve: list[tuple[int, float]] = []

    loss_initial = 0.0
    loss_final = 0.0
    for ep in range(1, epochs + 1):
        if sched_name == "HoldThenCosineCooldown" and ep > hold_epochs:
            cool_len = max(epochs - hold_epochs, 1)
            frac = float(ep - hold_epochs) / float(cool_len)
            lr_now = eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
        model.train()
        perm = torch.randperm(n_train, generator=torch_gen).to(device=runtime.device)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, eff_bs):
            idx = perm[start : start + eff_bs]
            xb = x_tr_t.index_select(0, idx)
            yb = y_tr_norm_t.index_select(0, idx)

            with autocast_context(runtime, phase="train"):
                if universe in ("pendulum", "lorenz", "maze"):
                    out = model.forward_normalized(xb)
                else:
                    out = model(xb)

            with autocast_context(runtime, phase="loss"):
                if universe in ("pendulum", "lorenz", "maze"):
                    loss = F.mse_loss(out.float(), yb.float())
                elif universe == "modular":
                    loss = F.cross_entropy(out.float(), yb.long())
                else:
                    n_slots = int(splits.extra["n_slots"])
                    n_cls = int(splits.extra["n_slot_classes"])
                    loss = F.cross_entropy(
                        out.float().reshape(-1, n_cls),
                        yb.long().reshape(-1),
                    )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 2.0)
            optimizer.step()
            ep_loss += float(loss.detach().cpu().item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()
        avg_loss = ep_loss / float(max(n_batches, 1))
        if ep == 1:
            loss_initial = avg_loss
        loss_final = avg_loss

        if universe == "modular" and (ep % eval_interval == 0 or ep == epochs):
            ev_acc = _evaluate_model_primary_metric("modular", model, splits, runtime.device)["val_acc"]
            val_acc_curve.append((ep, ev_acc))
            if ev_acc > peak_val_acc:
                peak_val_acc = ev_acc
            if t90 is None and ev_acc >= 0.90:
                t90 = ep
                min_post_t90_val_acc = ev_acc
            elif t90 is not None and min_post_t90_val_acc is not None:
                min_post_t90_val_acc = min(min_post_t90_val_acc, ev_acc)

    model.eval()
    adapter_diff, backbone_diff = _verify_frozen_invariance(model, frozen_before, buffers_before)
    post_fp = model.trunk.backbone_fingerprint_sha256()

    # Final evaluation + non-leaking probes + representation health.
    final_metrics = _evaluate_model_primary_metric(universe, model, splits, runtime.device)
    z_probe = _extract_latent(model, splits.x_probe, runtime.device)
    z_eval = _extract_latent(model, splits.x_eval, runtime.device)
    z_ghost = _extract_latent(model, splits.x_ghost, runtime.device)

    body_id = f"{universe}_r{lora_cfg.rank}_s{seed}"
    health = check_representation_health(
        EmbeddingBundle(
            body_id=body_id,
            layer_name="latent",
            anchor_ids=splits.eval_anchors.anchor_ids,
            embeddings=z_eval.astype(np.float32),
        )
    )
    ghost_graph = _build_ghost_graph_from_latent(
        splits.world_id,
        body_id,
        splits.ghost_anchors,
        z_ghost,
        splits.gt_ghost_chart,
        seed=seed * 100 + _UNIVERSE_ORDER.index(universe),
    )

    final_lora_vec = model.pack_trunk_weights()
    final_lora_l2 = float(np.linalg.norm(final_lora_vec))
    layer_group_l2 = [
        float(np.linalg.norm(final_lora_vec[s:e])) for s, e in model.layer_group_slices()
    ]

    record: dict[str, Any] = {
        "universe": universe,
        "rank": lora_cfg.rank,
        "seed": seed,
        "train_seconds": float(time.perf_counter() - t_start),
        "backbone_fingerprint_sha256": post_fp,
        "backbone_fingerprint_matched": bool(post_fp == ref_fp),
        "adapter_frozen_max_abs_diff": adapter_diff,
        "backbone_frozen_max_abs_diff": backbone_diff,
        "init_lora_l2": init_lora_l2,
        "final_lora_l2": final_lora_l2,
        "layer_group_l2": layer_group_l2,
        "effective_rank": float(health.effective_rank),
        "participation_ratio": float(health.participation_ratio),
        "is_collapsed": bool(health.is_collapsed),
        "initial_loss": float(loss_initial),
        "final_loss": float(loss_final),
        "optimizer_hyperparams": {
            "optimizer": "AdamW",
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": weight_decay,
            "grad_clip_norm": 2.0,
            "batch_size": eff_bs,
            "epochs": epochs,
            "hold_epochs": hold_epochs,
            "eta_min": eta_min,
            "scheduler": sched_name,
        },
    }

    if universe in ("pendulum", "lorenz", "maze"):
        probe_res = evaluate_frozen_linear_probe(z_probe, splits.y_probe, z_eval, splits.y_eval)
        record.update(
            {
                "val_r2": final_metrics["val_r2"],
                "probe_r2": float(probe_res.r2),
                "random_val_r2": rand_metrics["val_r2"],
                "oracle_gt_random": bool(final_metrics["val_r2"] > rand_metrics["val_r2"]),
                "primary_metric_name": "val_r2",
                "primary_metric": final_metrics["val_r2"],
            }
        )
    elif universe == "modular":
        probe_res = evaluate_frozen_classification_probe(
            z_probe, splits.y_probe, z_eval, splits.y_eval, num_classes=int(splits.extra["p"])
        )
        f_top5 = _compute_modular_f_top5(
            model, splits.extra["full_grid"], int(splits.extra["p"]), runtime.device
        )
        record.update(
            {
                "val_acc": final_metrics["val_acc"],
                "t90": t90,
                "peak_val_acc": float(peak_val_acc),
                "min_post_t90_val_acc": min_post_t90_val_acc,
                "probe_acc": float(probe_res.accuracy),
                "f_top5": float(f_top5),
                "random_val_acc": rand_metrics["val_acc"],
                "oracle_gt_random": bool(final_metrics["val_acc"] > rand_metrics["val_acc"]),
                "primary_metric_name": "val_acc",
                "primary_metric": final_metrics["val_acc"],
            }
        )
    else:  # dyck
        probe_em, probe_sa = _evaluate_dyck_probe(
            z_probe,
            splits.y_probe,
            z_eval,
            splits.y_eval,
            int(splits.extra["n_slots"]),
            int(splits.extra["n_slot_classes"]),
        )
        record.update(
            {
                "exact_match": final_metrics["exact_match"],
                "slot_acc": final_metrics["slot_acc"],
                "probe_exact_match": float(probe_em),
                "probe_slot_acc": float(probe_sa),
                "random_exact_match": rand_metrics["exact_match"],
                "random_slot_acc": rand_metrics["slot_acc"],
                "oracle_gt_random": bool(
                    final_metrics["exact_match"] > rand_metrics["exact_match"]
                    or final_metrics["slot_acc"] > rand_metrics["slot_acc"]
                ),
                "primary_metric_name": "exact_match",
                "primary_metric": final_metrics["exact_match"],
                "dyck_max_depth": int(splits.extra["max_depth"]),
                "dyck_depth_note": str(splits.extra["requested_max_depth_note"]),
            }
        )

    return model, ghost_graph, record


def _run_ast_self_check() -> dict[str, Any]:
    genesis_dir = _REPO_ROOT / "src" / "ghost" / "genesis"
    target_files = ("lora_trunk.py", "weight_diffusion.py", "weight_codec.py", "conditioning.py")
    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    total_asserts = 0
    inv1_violations: list[str] = []
    for fname in target_files:
        path = genesis_dir / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        total_asserts += sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
        for n in ast.walk(tree):
            mods: list[str] = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module is not None:
                mods = [n.module]
            for mod in mods:
                if any(mod == pref or mod.startswith(f"{pref}.") for pref in forbidden_prefixes):
                    inv1_violations.append(f"{fname}:{mod}")
    return {
        "bare_assert_count": total_asserts,
        "inv1_violations": inv1_violations,
        "pass": bool(total_asserts == 0 and len(inv1_violations) == 0),
    }


def _evaluate_rank_subspace_and_wd(
    rank: int,
    trained_items: list[tuple[str, int, LoRATrunkModel, UniverseSplits, GhostGraph, dict[str, Any]]],
    *,
    quick: bool,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    w_all = np.stack([item[2].pack_trunk_weights() for item in trained_items], axis=0)
    graphs = [item[4] for item in trained_items]
    layer_groups = trained_items[0][2].layer_group_slices()

    # Raw cross-domain L2 ratio.
    raw_l2_by_u: dict[str, list[float]] = {u: [] for u in _UNIVERSE_ORDER}
    for u, _, _, _, _, rec in trained_items:
        raw_l2_by_u[u].append(float(rec["final_lora_l2"]))
    raw_means = {u: float(np.mean(vals)) for u, vals in raw_l2_by_u.items()}
    raw_l2_ratio = float(max(raw_means.values()) / max(min(raw_means.values()), 1e-12))

    # Direction L2 ratio under norm_decoupled_group.
    eps_sq = 1e-12
    w_dir = np.empty_like(w_all, dtype=np.float64)
    for start, stop in layer_groups:
        blk = w_all[:, start:stop].astype(np.float64)
        s_g = np.sqrt(np.mean(blk * blk, axis=1, keepdims=True) + eps_sq)
        w_dir[:, start:stop] = blk / s_g
    dir_l2_by_u: dict[str, list[float]] = {u: [] for u in _UNIVERSE_ORDER}
    for idx, (u, _, _, _, _, _) in enumerate(trained_items):
        dir_l2_by_u[u].append(float(np.linalg.norm(w_dir[idx])))
    dir_means = {u: float(np.mean(vals)) for u, vals in dir_l2_by_u.items()}
    dir_l2_ratio = float(max(dir_means.values()) / max(min(dir_means.values()), 1e-12))

    # Compare coord_zscore vs norm_decoupled_group with auto-rank SVD (threshold 0.95).
    wd_epochs = 20 if quick else 80
    wd_results: dict[str, Any] = {}
    ndg_wd: ConditionalWeightDiffusion | None = None

    for norm_mode in ("coord_zscore", "norm_decoupled_group"):
        cfg = WeightDiffusionConfig.u3_preset(
            normalization_mode=norm_mode,
            svd_variance_threshold=0.95,
            max_latent_dim=64,
            epochs=wd_epochs,
            hidden_dim=64 if quick else 128,
            n_blocks=2 if quick else 3,
            diffusion_steps=20 if quick else 40,
            seed=rank * 17,
        )
        wd = ConditionalWeightDiffusion(cfg)
        train_res = wd.fit(w_all, graphs, layer_groups=layer_groups, runtime_config=runtime_cfg)
        w_rec = wd.reconstruct_weights(w_all)

        # Evaluate 5-universe task performance retention after SVD reconstruction.
        retention_by_u: dict[str, list[float]] = {u: [] for u in _UNIVERSE_ORDER}
        rec_metric_by_u: dict[str, list[float]] = {u: [] for u in _UNIVERSE_ORDER}
        for idx, (u, _, model, splits, _, rec) in enumerate(trained_items):
            orig_w = model.pack_trunk_weights()
            try:
                model.unpack_trunk_weights(w_rec[idx])
                m_rec = _evaluate_model_primary_metric(u, model, splits, runtime.device)
                pname = str(rec["primary_metric_name"])
                oracle_val = float(rec["primary_metric"])
                rec_val = float(m_rec[pname])
                ratio = float(rec_val / oracle_val) if abs(oracle_val) > 1e-8 else 0.0
                rec_metric_by_u[u].append(rec_val)
                retention_by_u[u].append(ratio)
            finally:
                model.unpack_trunk_weights(orig_w)

        mean_ret = {u: float(np.mean(vals)) for u, vals in retention_by_u.items()}
        mean_rec_m = {u: float(np.mean(vals)) for u, vals in rec_metric_by_u.items()}
        wd_results[norm_mode] = {
            "dir_latent_dim": int(wd.dir_latent_dim),
            "total_latent_dim": int(wd.latent_dim),
            "explained_variance_ratio": float(train_res.explained_variance_ratio),
            "initial_loss": float(train_res.initial_loss),
            "final_loss": float(train_res.final_loss),
            "reconstructed_primary_metric_by_universe": mean_rec_m,
            "retention_ratio_by_universe": mean_ret,
            "min_retention_ratio": float(min(mean_ret.values())),
        }
        if norm_mode == "norm_decoupled_group":
            ndg_wd = wd

    # Mini Reflow 4-step distillation smoke on norm_decoupled_group teacher.
    if ndg_wd is None:
        raise RuntimeError("Missing norm_decoupled_group WD instance.")
    pairs = ndg_wd.generate_reflow_pairs(
        graphs,
        n_pairs_per_graph=2 if quick else 4,
        seed=rank * 29,
    )
    student, distill_res = ndg_wd.distill_reflow(
        pairs,
        epochs=20 if quick else 60,
        student_steps=4,
        seed=rank * 31,
        runtime_config=runtime_cfg,
    )

    t0 = time.perf_counter()
    teacher_sample = ndg_wd.sample_weights(graphs[0], seed=0, n_samples=4)
    teacher_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    student_sample_4 = student.sample_weights(graphs[0], seed=0, n_samples=4, steps=4)
    student_ms = (time.perf_counter() - t1) * 1000.0

    student_sample_1 = student.sample_weights(graphs[0], seed=0, n_samples=2, steps=1)
    speedup = float(teacher_ms / max(student_ms, 1e-6))

    reflow_smoke = {
        "teacher_steps": int(ndg_wd.config.diffusion_steps),
        "student_steps": 4,
        "n_pairs": int(pairs.n_pairs),
        "distill_initial_loss": float(distill_res.initial_loss),
        "distill_final_loss": float(distill_res.final_loss),
        "teacher_sample_ms": float(teacher_ms),
        "student_4step_sample_ms": float(student_ms),
        "speedup_ratio": speedup,
        "teacher_all_finite": bool(np.all(np.isfinite(teacher_sample))),
        "student_4step_all_finite": bool(np.all(np.isfinite(student_sample_4))),
        "student_1step_all_finite": bool(np.all(np.isfinite(student_sample_1))),
    }

    return {
        "raw_lora_l2_by_universe": raw_means,
        "raw_cross_domain_l2_ratio": raw_l2_ratio,
        "norm_decoupled_dir_l2_by_universe": dir_means,
        "norm_decoupled_dir_l2_ratio": dir_l2_ratio,
        "subspace_comparison": wd_results,
        "reflow_smoke": reflow_smoke,
    }


def _aggregate_rank_summary(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in _UNIVERSE_ORDER}
    for rec in records:
        by_u[str(rec["universe"])].append(rec)

    agg: dict[str, dict[str, Any]] = {}
    for u, recs in by_u.items():
        base: dict[str, Any] = {
            "n_seeds": len(recs),
            "mean_final_lora_l2": float(np.mean([r["final_lora_l2"] for r in recs])),
            "mean_effective_rank": float(np.mean([r["effective_rank"] for r in recs])),
            "any_collapsed": bool(any(r["is_collapsed"] for r in recs)),
            "all_oracle_gt_random": bool(all(r["oracle_gt_random"] for r in recs)),
            "all_frozen_exact": bool(
                all(
                    r["backbone_fingerprint_matched"]
                    and r["adapter_frozen_max_abs_diff"] == 0.0
                    and r["backbone_frozen_max_abs_diff"] == 0.0
                    for r in recs
                )
            ),
        }
        if u in ("pendulum", "lorenz", "maze"):
            base["mean_val_r2"] = float(np.mean([r["val_r2"] for r in recs]))
            base["mean_probe_r2"] = float(np.mean([r["probe_r2"] for r in recs]))
            base["mean_random_val_r2"] = float(np.mean([r["random_val_r2"] for r in recs]))
        elif u == "modular":
            t90_vals = [r["t90"] for r in recs if r["t90"] is not None]
            post_vals = [r["min_post_t90_val_acc"] for r in recs if r["min_post_t90_val_acc"] is not None]
            base["mean_val_acc"] = float(np.mean([r["val_acc"] for r in recs]))
            base["mean_peak_val_acc"] = float(np.mean([r["peak_val_acc"] for r in recs]))
            base["mean_probe_acc"] = float(np.mean([r["probe_acc"] for r in recs]))
            base["mean_f_top5"] = float(np.mean([r["f_top5"] for r in recs]))
            base["mean_random_val_acc"] = float(np.mean([r["random_val_acc"] for r in recs]))
            base["t90_per_seed"] = [r["t90"] for r in recs]
            base["mean_t90"] = float(np.mean(t90_vals)) if t90_vals else None
            base["min_post_t90_val_acc"] = float(min(post_vals)) if post_vals else None
        else:  # dyck
            base["mean_exact_match"] = float(np.mean([r["exact_match"] for r in recs]))
            base["mean_slot_acc"] = float(np.mean([r["slot_acc"] for r in recs]))
            base["mean_probe_exact_match"] = float(np.mean([r["probe_exact_match"] for r in recs]))
            base["mean_probe_slot_acc"] = float(np.mean([r["probe_slot_acc"] for r in recs]))
            base["mean_random_exact_match"] = float(np.mean([r["random_exact_match"] for r in recs]))
            base["mean_random_slot_acc"] = float(np.mean([r["random_slot_acc"] for r in recs]))
        agg[u] = base
    return agg


def _evaluate_preregistered_gates(
    ranks: tuple[int, ...],
    per_rank: dict[str, Any],
    ast_check: dict[str, Any],
) -> dict[str, Any]:
    # Check G2, G3, G4, G5 for each rank independently, and check if a single rank passes G2..G5.
    rank_checks: dict[str, dict[str, bool]] = {}
    for r in ranks:
        rkey = str(r)
        agg = per_rank[rkey]["universe_summary"]
        sub = per_rank[rkey]["subspace_and_wd"]
        ndg = sub["subspace_comparison"]["norm_decoupled_group"]

        mod = agg["modular"]
        g2 = bool(
            mod["mean_val_acc"] >= 0.90
            and mod["mean_f_top5"] >= 0.65
            and mod["mean_probe_acc"] >= 0.50
            and mod["all_oracle_gt_random"]
        )

        dyck = agg["dyck"]
        g3 = bool(
            dyck["mean_exact_match"] >= 0.80
            and dyck["mean_slot_acc"] >= 0.95
            and dyck["all_oracle_gt_random"]
        )

        g4 = bool(
            all(
                agg[u]["mean_val_r2"] >= 0.90
                and agg[u]["mean_probe_r2"] >= 0.85
                and agg[u]["all_oracle_gt_random"]
                for u in ("pendulum", "lorenz", "maze")
            )
        )

        scale_ok = bool(
            sub["raw_cross_domain_l2_ratio"] <= 2.0
            or sub["norm_decoupled_dir_l2_ratio"] <= 1.05
        )
        svd_ret_ok = bool(
            ndg["explained_variance_ratio"] >= 0.95 and ndg["min_retention_ratio"] >= 0.90
        )
        g5 = bool(scale_ok and svd_ret_ok)

        rank_checks[rkey] = {
            "U3A-G2": g2,
            "U3A-G3": g3,
            "U3A-G4": g4,
            "U3A-G5": g5,
            "all_g2_to_g5": bool(g2 and g3 and g4 and g5),
        }

    # Select best rank (preferring any rank that satisfies all G2..G5, else highest pass count).
    selected_rank = max(
        ranks,
        key=lambda r: (
            int(rank_checks[str(r)]["all_g2_to_g5"]),
            sum(int(rank_checks[str(r)][k]) for k in ("U3A-G2", "U3A-G3", "U3A-G4", "U3A-G5")),
            r,
        ),
    )
    sel = rank_checks[str(selected_rank)]

    all_frozen_ok = all(
        per_rank[str(r)]["all_frozen_exact"]
        and per_rank[str(r)]["subspace_and_wd"]["reflow_smoke"]["teacher_all_finite"]
        and per_rank[str(r)]["subspace_and_wd"]["reflow_smoke"]["student_4step_all_finite"]
        and per_rank[str(r)]["subspace_and_wd"]["reflow_smoke"]["student_1step_all_finite"]
        for r in ranks
    )
    g1_pilot = bool(ast_check["pass"] and all_frozen_ok)

    gate_status = {
        "U3A-G1": "PASS" if g1_pilot else "FAIL",
        "U3A-G2": "PASS" if sel["U3A-G2"] else "FAIL",
        "U3A-G3": "PASS" if sel["U3A-G3"] else "FAIL",
        "U3A-G4": "PASS" if sel["U3A-G4"] else "FAIL",
        "U3A-G5": "PASS" if sel["U3A-G5"] else "FAIL",
    }
    n_pass = sum(1 for v in gate_status.values() if v == "PASS")
    overall = "PASS" if n_pass == 5 else ("PARTIAL" if n_pass > 0 else "FAIL")
    return {
        "selected_rank": int(selected_rank),
        "per_rank_checks": rank_checks,
        "gates": gate_status,
        "overall_status": overall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Ghost Phase U-3A P-1 Pilot")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp12_u3a_pilot",
        help="Directory for summary.json output (never under artifacts/).",
    )
    parser.add_argument("--quick", action="store_true", help="Run fast <30s smoke mode.")
    parser.add_argument("--device", type=str, default="auto", help="Device spec (auto/cpu/cuda/mps).")
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 autocast where supported.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if "artifacts" in out_dir.parts:
        raise ValueError("Refusing to write exp12_u3a_pilot outputs inside artifacts/.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    runtime_cfg = RuntimePrecisionConfig(device=args.device, use_bf16=bool(args.bf16))
    runtime = resolve_runtime(runtime_cfg)

    ranks: tuple[int, ...] = (8,) if args.quick else (8, 16)
    seeds: tuple[int, ...] = (0,) if args.quick else (0, 1)

    print(
        f"[exp12_u3a_pilot] mode={'quick' if args.quick else 'full'} "
        f"device={runtime.device} amp={runtime.amp_enabled} ranks={ranks} seeds={seeds}"
    )

    ast_check = _run_ast_self_check()
    per_rank_out: dict[str, Any] = {}

    for rank in ranks:
        lora_cfg = FixedBasisLoRAConfig(
            backbone_config=_BACKBONE_CFG,
            rank=rank,
            alpha=16.0,
            backbone_seed=0,
            basis_seed=100,
        )
        ref_trunk = FixedBasisLoRATrunk(lora_cfg)
        canonical_fp = ref_trunk.backbone_fingerprint_sha256()

        trained_items: list[
            tuple[str, int, LoRATrunkModel, UniverseSplits, GhostGraph, dict[str, Any]]
        ] = []
        records: list[dict[str, Any]] = []

        for seed in seeds:
            splits_map = {
                "pendulum": _build_pendulum_splits(seed),
                "lorenz": _build_lorenz_splits(seed),
                "maze": _build_maze_splits(seed),
                "modular": _build_modular_splits(seed),
                "dyck": _build_dyck_splits(seed),
            }
            for u in _UNIVERSE_ORDER:
                model, ghost_graph, rec = _train_single_universe(
                    u,
                    splits_map[u],
                    lora_cfg,
                    seed=seed,
                    quick=args.quick,
                    runtime=runtime,
                )
                rec["matches_canonical_backbone_fp"] = bool(
                    rec["backbone_fingerprint_sha256"] == canonical_fp
                )
                trained_items.append((u, seed, model, splits_map[u], ghost_graph, rec))
                records.append(rec)
                print(
                    f"  [rank={rank:2d} seed={seed} {u:8s}] "
                    f"{rec['primary_metric_name']}={rec['primary_metric']:.4f} "
                    f"lora_l2={rec['final_lora_l2']:.3f} eff_rank={rec['effective_rank']:.2f} "
                    f"({rec['train_seconds']:.1f}s)"
                )

        agg = _aggregate_rank_summary(records)
        sub_wd = _evaluate_rank_subspace_and_wd(
            rank,
            trained_items,
            quick=args.quick,
            runtime=runtime,
            runtime_cfg=runtime_cfg,
        )
        all_frozen_exact = bool(
            all(
                r["matches_canonical_backbone_fp"]
                and r["adapter_frozen_max_abs_diff"] == 0.0
                and r["backbone_frozen_max_abs_diff"] == 0.0
                for r in records
            )
        )
        per_rank_out[str(rank)] = {
            "lora_config": lora_cfg.to_dict(),
            "canonical_backbone_fingerprint_sha256": canonical_fp,
            "trainable_param_count": int(ref_trunk.build_manifest().total_params),
            "n_layer_groups": len(ref_trunk.layer_group_slices()),
            "all_frozen_exact": all_frozen_exact,
            "runs": records,
            "universe_summary": agg,
            "subspace_and_wd": sub_wd,
        }

    gate_eval = _evaluate_preregistered_gates(ranks, per_rank_out, ast_check)
    summary = {
        "experiment": "exp12_u3a_pilot",
        "mode": "quick" if args.quick else "full",
        "elapsed_seconds": float(time.perf_counter() - t_total),
        "runtime": runtime.to_dict(),
        "backbone_config": _BACKBONE_CFG.to_dict(),
        "ranks": list(ranks),
        "seeds": list(seeds),
        "ast_self_check": ast_check,
        "per_rank": per_rank_out,
        "gate_evaluation": gate_eval,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[exp12_u3a_pilot] Done in {summary['elapsed_seconds']:.1f}s -> {summary_path}")
    for r in ranks:
        rkey = str(r)
        pinfo = per_rank_out[rkey]
        print(f"=== Rank {r} (params={pinfo['trainable_param_count']}, frozen_exact={pinfo['all_frozen_exact']}) ===")
        for u in _UNIVERSE_ORDER:
            us = pinfo["universe_summary"][u]
            print(f"  {u:8s}: {json.dumps(us, sort_keys=True)}")
        sw = pinfo["subspace_and_wd"]
        print(f"  subspace_and_wd: {json.dumps(sw, sort_keys=True)}")
    print(f"[exp12_u3a_pilot] Gates (rank={gate_eval['selected_rank']}): {gate_eval['gates']} -> {gate_eval['overall_status']}")


if __name__ == "__main__":
    main()
