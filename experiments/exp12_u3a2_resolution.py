"""Phase U-3A.2 Targeted Resolution: Factor-Decomposition Ablation & 5-Universe Unified Verification.

Resolves the two ``PARTIAL`` gates from ``exp12_u3a_pilot.py`` (kept untouched as an
immutable baseline) via domain-agnostic ``base_init_scale`` scaling, constant LoRA
scaling (``alpha = 2.0 * rank``), unclipped Grokking optimization for Modular Z_59,
and adequate update steps for Maze:

  Stage 1 (seed=0, Modular Z_59 + Maze):
    Structured grid over ``base_init_scale in {1.0, 0.25, 0.1}`` and
    ``rank in {16, 24, 32}`` (``alpha = 2.0 * rank``, ``trainable_params <= 55,000``),
    plus a frozen-adapter ``pos_scale`` 1-factor check on Modular.
    Mechanically selects a single best domain-agnostic ``(base_init_scale, rank, alpha)``.

  Stage 2 (fixed seeds=(0, 1) x all 5 universes = 10 trunks):
    Evaluates the single selected ``FixedBasisLoRAConfig`` across Pendulum, Lorenz,
    Maze, Modular Z_59, and Dyck-2 (k=2, D=7, 255 states), audits ``coord_zscore`` vs
    ``norm_decoupled_group`` cross-domain L2 symmetry and auto-rank SVD (>=95% variance)
    5-universe retention, runs a mini ``ConditionalWeightDiffusion`` (``u3_preset``) +
    4-step / 1-step Reflow distillation smoke (0-grad, finite, deterministic), and
    mechanically evaluates preregistered gates ``U3A2-G1..G5`` without threshold relaxation.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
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
_MAX_TRAINABLE_PARAMS: int = 55_000
_MAX_RANK: int = 32
_LORA_SCALING: float = 2.0


def _make_backbone_config(base_init_scale: float) -> CanonicalBackboneConfig:
    return CanonicalBackboneConfig(
        d_model=64,
        nhead=4,
        dim_feedforward=192,
        n_blocks=3,
        latent_dim=32,
        n_loops=1,
        activation="gelu",
        base_init_scale=float(base_init_scale),
    )


def _make_lora_config(base_init_scale: float, rank: int) -> FixedBasisLoRAConfig:
    return FixedBasisLoRAConfig(
        backbone_config=_make_backbone_config(base_init_scale),
        rank=int(rank),
        alpha=float(_LORA_SCALING * int(rank)),
        backbone_seed=0,
        basis_seed=100,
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
        {"train": 2000, "probe_train": 500, "eval": 500, "ghost_pool": 200},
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

    n_probe_classes = int(np.unique(y_pr).shape[0])
    if n_probe_classes != p:
        raise RuntimeError(
            f"Modular probe_train must cover all {p} residue classes, got {n_probe_classes}."
        )

    grid_a, grid_b = np.meshgrid(
        np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
    )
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
            "probe_train_unique_classes": n_probe_classes,
        },
    )


def _build_dyck_splits(seed: int) -> UniverseSplits:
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
            "vocab_size": 9,
            "seq_len": 20,
            "n_slots": int(y_tr.shape[1]),
            "n_slot_classes": 3,
            "output_dim": int(y_tr.shape[1]) * 3,
            "task_type": "dyck_multislot",
        },
    )


def _build_splits_for_universe(universe: str, seed: int) -> UniverseSplits:
    if universe == "pendulum":
        return _build_pendulum_splits(seed)
    if universe == "lorenz":
        return _build_lorenz_splits(seed)
    if universe == "maze":
        return _build_maze_splits(seed)
    if universe == "modular":
        return _build_modular_splits(seed)
    if universe == "dyck":
        return _build_dyck_splits(seed)
    raise ValueError(f"Unknown universe: {universe!r}")


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_modular_f_top5(
    model: LoRATrunkModel,
    full_grid: np.ndarray,
    p: int,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(full_grid).to(device=device)
        logits = to_fp32_cpu_numpy(model(x_t), name="modular_grid_logits")
    grid_logits = logits.reshape(p, p, p).astype(np.float64)
    centered = grid_logits - np.mean(grid_logits, axis=(0, 1), keepdims=True)
    fft2 = np.fft.fft2(centered, axes=(0, 1))
    power = np.sum(np.abs(fft2) ** 2, axis=2)
    power[0, 0] = 0.0
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        return 0.0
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


def _snapshot_frozen_state(
    model: LoRATrunkModel,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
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


def _extract_latent(
    model: LoRATrunkModel,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=device)
            _, feats = model.forward_with_features(xb)
            chunks.append(to_fp32_cpu_numpy(feats["latent"], name="latent"))
    return np.concatenate(chunks, axis=0)


def _predict_all(
    model: LoRATrunkModel,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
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
    *,
    modular_pos_scale: float = 0.25,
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
                pos_scale=float(modular_pos_scale),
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
    modular_pos_scale: float = 0.25,
    build_ghost: bool = True,
) -> tuple[LoRATrunkModel, GhostGraph | None, dict[str, Any]]:
    t_start = time.perf_counter()
    torch_gen, _ = seed_runtime(
        seed * 1000 + _UNIVERSE_ORDER.index(universe) * 31 + lora_cfg.rank
    )

    model = _build_model_for_universe(
        universe,
        splits,
        lora_cfg,
        seed=seed,
        modular_pos_scale=modular_pos_scale,
    )
    model = model.to(device=runtime.device)
    init_lora_vec = model.pack_trunk_weights()
    init_lora_l2 = float(np.linalg.norm(init_lora_vec))
    ref_fp = model.trunk.backbone_fingerprint_sha256()
    frozen_before, buffers_before = _snapshot_frozen_state(model)

    rand_metrics = _evaluate_model_primary_metric(universe, model, splits, runtime.device)

    betas = (0.9, 0.98)
    eps = 1e-8
    grad_clip_norm: float | None = 2.0
    hold_steps = 0
    total_steps_target: int | None = None

    if universe in ("pendulum", "lorenz"):
        lr = 4e-3
        eta_min = 2e-4
        weight_decay = 1e-2
        epochs = 20 if quick else 120
        batch_size = 128
        sched_name = "CosineAnnealingLR"
    elif universe == "maze":
        lr = 4e-3
        eta_min = 2e-4
        weight_decay = 1e-2
        epochs = 25 if quick else 260
        batch_size = 64
        sched_name = "CosineAnnealingLR"
    elif universe == "modular":
        lr = 5e-3
        eta_min = 2e-4
        weight_decay = 1.5
        grad_clip_norm = None  # Explicitly disabled to preserve Grokking phase-transition spikes.
        batch_size = 512
        hold_steps = 40 if quick else 3500
        cool_steps = 20 if quick else 1000
        total_steps_target = hold_steps + cool_steps
        n_batches_per_ep = max(1, math.ceil(int(splits.x_train.shape[0]) / batch_size))
        epochs = max(1, math.ceil(total_steps_target / n_batches_per_ep))
        sched_name = "HoldThenCosineCooldownSteps"
    else:  # dyck
        lr = 5e-3
        eta_min = 2e-4
        weight_decay = 1e-2
        epochs = 15 if quick else 120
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
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=eta_min
        )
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

    eval_step_interval = 15 if quick else 100
    t90_step: int | None = None
    peak_val_acc = 0.0
    min_post_t90_val_acc: float | None = None
    val_acc_curve: list[tuple[int, float]] = []

    loss_initial: float | None = None
    loss_final = 0.0
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=torch_gen).to(device=runtime.device)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, eff_bs):
            if total_steps_target is not None and global_step >= total_steps_target:
                break

            if sched_name == "HoldThenCosineCooldownSteps" and total_steps_target is not None:
                step_next = global_step + 1
                if step_next > hold_steps:
                    cool_len = max(total_steps_target - hold_steps, 1)
                    frac = min(1.0, float(step_next - hold_steps) / float(cool_len))
                    lr_now = eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * frac))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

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
            if grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
            optimizer.step()

            global_step += 1
            step_loss = float(loss.detach().cpu().item())
            if loss_initial is None:
                loss_initial = step_loss
            loss_final = step_loss
            ep_loss += step_loss
            n_batches += 1

            if universe == "modular" and total_steps_target is not None:
                if global_step % eval_step_interval == 0 or global_step == total_steps_target:
                    ev_acc = _evaluate_model_primary_metric(
                        "modular", model, splits, runtime.device
                    )["val_acc"]
                    val_acc_curve.append((global_step, ev_acc))
                    if ev_acc > peak_val_acc:
                        peak_val_acc = ev_acc
                    if t90_step is None and ev_acc >= 0.90:
                        t90_step = global_step
                        min_post_t90_val_acc = ev_acc
                    elif t90_step is not None and min_post_t90_val_acc is not None:
                        min_post_t90_val_acc = min(min_post_t90_val_acc, ev_acc)
                    model.train()

        if scheduler is not None:
            scheduler.step()
        if n_batches > 0 and universe != "modular":
            loss_final = ep_loss / float(n_batches)
        if total_steps_target is not None and global_step >= total_steps_target:
            break

    model.eval()
    adapter_diff, backbone_diff = _verify_frozen_invariance(model, frozen_before, buffers_before)
    post_fp = model.trunk.backbone_fingerprint_sha256()

    final_metrics = _evaluate_model_primary_metric(universe, model, splits, runtime.device)
    z_probe = _extract_latent(model, splits.x_probe, runtime.device)
    z_eval = _extract_latent(model, splits.x_eval, runtime.device)

    body_id = (
        f"{universe}_s{lora_cfg.backbone_config.base_init_scale:g}_r{lora_cfg.rank}_seed{seed}"
    )
    health = check_representation_health(
        EmbeddingBundle(
            body_id=body_id,
            layer_name="latent",
            anchor_ids=splits.eval_anchors.anchor_ids,
            embeddings=z_eval.astype(np.float32),
        )
    )

    ghost_graph: GhostGraph | None = None
    if build_ghost:
        z_ghost = _extract_latent(model, splits.x_ghost, runtime.device)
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
        "base_init_scale": float(lora_cfg.backbone_config.base_init_scale),
        "rank": int(lora_cfg.rank),
        "alpha": float(lora_cfg.alpha),
        "scaling": float(lora_cfg.alpha / float(lora_cfg.rank)),
        "trainable_param_count": int(model.trunk.build_manifest().total_params),
        "seed": int(seed),
        "train_seconds": float(time.perf_counter() - t_start),
        "backbone_fingerprint_sha256": post_fp,
        "backbone_fingerprint_matched": bool(post_fp == ref_fp),
        "adapter_frozen_max_abs_diff": float(adapter_diff),
        "backbone_frozen_max_abs_diff": float(backbone_diff),
        "init_lora_l2": float(init_lora_l2),
        "final_lora_l2": float(final_lora_l2),
        "layer_group_l2": layer_group_l2,
        "effective_rank": float(health.effective_rank),
        "participation_ratio": float(health.participation_ratio),
        "is_collapsed": bool(health.is_collapsed),
        "initial_loss": float(loss_initial if loss_initial is not None else 0.0),
        "final_loss": float(loss_final),
        "optimizer_hyperparams": {
            "optimizer": "AdamW",
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "batch_size": eff_bs,
            "epochs": epochs,
            "total_steps": global_step,
            "hold_steps": hold_steps,
            "eta_min": eta_min,
            "scheduler": sched_name,
            "modular_pos_scale": float(modular_pos_scale) if universe == "modular" else None,
        },
    }

    if universe in ("pendulum", "lorenz", "maze"):
        probe_res = evaluate_frozen_linear_probe(z_probe, splits.y_probe, z_eval, splits.y_eval)
        record.update(
            {
                "val_r2": float(final_metrics["val_r2"]),
                "probe_r2": float(probe_res.r2),
                "random_val_r2": float(rand_metrics["val_r2"]),
                "oracle_gt_random": bool(final_metrics["val_r2"] > rand_metrics["val_r2"]),
                "primary_metric_name": "val_r2",
                "primary_metric": float(final_metrics["val_r2"]),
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
                "val_acc": float(final_metrics["val_acc"]),
                "t90": t90_step,
                "t90_step": t90_step,
                "peak_val_acc": float(peak_val_acc),
                "min_post_t90_val_acc": min_post_t90_val_acc,
                "probe_acc": float(probe_res.accuracy),
                "f_top5": float(f_top5),
                "random_val_acc": float(rand_metrics["val_acc"]),
                "oracle_gt_random": bool(final_metrics["val_acc"] > rand_metrics["val_acc"]),
                "primary_metric_name": "val_acc",
                "primary_metric": float(final_metrics["val_acc"]),
                "eval_step_interval": int(eval_step_interval),
                "val_acc_curve_tail": [
                    {"step": int(st), "val_acc": float(va)} for st, va in val_acc_curve[-8:]
                ],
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
                "exact_match": float(final_metrics["exact_match"]),
                "slot_acc": float(final_metrics["slot_acc"]),
                "probe_exact_match": float(probe_em),
                "probe_slot_acc": float(probe_sa),
                "random_exact_match": float(rand_metrics["exact_match"]),
                "random_slot_acc": float(rand_metrics["slot_acc"]),
                "oracle_gt_random": bool(
                    final_metrics["exact_match"] > rand_metrics["exact_match"]
                    or final_metrics["slot_acc"] > rand_metrics["slot_acc"]
                ),
                "primary_metric_name": "exact_match",
                "primary_metric": float(final_metrics["exact_match"]),
                "dyck_max_depth": int(splits.extra["max_depth"]),
            }
        )

    return model, ghost_graph, record


def _worker_train_job(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable CPU worker for parallel training jobs."""
    torch.set_num_threads(int(job.get("num_threads", 1)))
    universe = str(job["universe"])
    base_init_scale = float(job["base_init_scale"])
    rank = int(job["rank"])
    seed = int(job["seed"])
    quick = bool(job["quick"])
    modular_pos_scale = float(job.get("modular_pos_scale", 0.25))
    build_ghost = bool(job.get("build_ghost", False))
    return_weights = bool(job.get("return_weights", False))

    runtime_cfg = RuntimePrecisionConfig(
        device=str(job.get("device", "cpu")),
        use_bf16=bool(job.get("use_bf16", False)),
    )
    runtime = resolve_runtime(runtime_cfg)
    lora_cfg = _make_lora_config(base_init_scale, rank)
    splits = _build_splits_for_universe(universe, seed)

    model, ghost_graph, rec = _train_single_universe(
        universe,
        splits,
        lora_cfg,
        seed=seed,
        quick=quick,
        runtime=runtime,
        modular_pos_scale=modular_pos_scale,
        build_ghost=build_ghost,
    )
    out: dict[str, Any] = {
        "job_key": job["job_key"],
        "record": rec,
    }
    if return_weights:
        out["packed_trunk_weights"] = model.pack_trunk_weights()
        out["head_state_dict"] = {
            k: v.detach().cpu().clone() for k, v in model.output_head.state_dict().items()
        }
        out["ghost_graph"] = ghost_graph
    return out


def _run_jobs(
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    runtime: ResolvedRuntime,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    if workers <= 1 or runtime.device.type != "cpu" or len(jobs) <= 1:
        for job in jobs:
            res = _worker_train_job({**job, "num_threads": torch.get_num_threads()})
            results[str(res["job_key"])] = res
        return results

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        for res in ex.map(_worker_train_job, jobs):
            results[str(res["job_key"])] = res
    return results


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


def _run_stage1_ablation(
    *,
    quick: bool,
    workers: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    if quick:
        grid: list[tuple[float, int]] = [(1.0, 16), (0.25, 24)]
    else:
        grid = [
            (1.0, 16),
            (0.25, 16),
            (0.1, 16),
            (1.0, 24),
            (0.25, 24),
            (0.1, 24),
            (0.25, 32),
            (0.1, 32),
        ]

    jobs: list[dict[str, Any]] = []
    for scale, rank in grid:
        for u in ("modular", "maze"):
            jobs.append(
                {
                    "job_key": f"s{scale:g}_r{rank}_{u}",
                    "universe": u,
                    "base_init_scale": scale,
                    "rank": rank,
                    "seed": 0,
                    "quick": quick,
                    "device": runtime_cfg.device,
                    "use_bf16": runtime_cfg.use_bf16,
                    "modular_pos_scale": 0.0,
                    "build_ghost": False,
                    "return_weights": False,
                    "num_threads": 1,
                }
            )

    # 1-factor pos_scale=0.25 vs 0.0 ablation on (0.1, r=32) [or (0.25, r=24) in quick mode] for Modular.
    pos_ablation_scale, pos_ablation_rank = (0.25, 24) if quick else (0.1, 32)
    pos_key = f"pos_ablation_s{pos_ablation_scale:g}_r{pos_ablation_rank}_pos025"
    jobs.append(
        {
            "job_key": pos_key,
            "universe": "modular",
            "base_init_scale": pos_ablation_scale,
            "rank": pos_ablation_rank,
            "seed": 0,
            "quick": quick,
            "device": runtime_cfg.device,
            "use_bf16": runtime_cfg.use_bf16,
            "modular_pos_scale": 0.25,
            "build_ghost": False,
            "return_weights": False,
            "num_threads": 1,
        }
    )

    print(
        f"[exp12_u3a2] Stage 1 ablation: {len(grid)} (scale, rank) candidates "
        f"+ pos_scale=0.25 OFAT check ({len(jobs)} jobs, workers={workers})"
    )
    res_map = _run_jobs(jobs, workers=workers, runtime=runtime)

    candidates: list[dict[str, Any]] = []
    for scale, rank in grid:
        mod_rec = res_map[f"s{scale:g}_r{rank}_modular"]["record"]
        maze_rec = res_map[f"s{scale:g}_r{rank}_maze"]["record"]

        param_count = int(mod_rec["trainable_param_count"])
        param_ok = bool(rank <= _MAX_RANK and param_count <= _MAX_TRAINABLE_PARAMS)
        mod_pass = bool(
            mod_rec["val_acc"] >= 0.90
            and mod_rec["f_top5"] >= 0.65
            and mod_rec["probe_acc"] >= 0.50
            and mod_rec["oracle_gt_random"]
        )
        maze_pass = bool(
            maze_rec["val_r2"] >= 0.90
            and maze_rec["probe_r2"] >= 0.85
            and maze_rec["oracle_gt_random"]
        )
        both_pass = bool(mod_pass and maze_pass and param_ok)
        composite_score = float(
            mod_rec["val_acc"]
            + mod_rec["f_top5"]
            + mod_rec["probe_acc"]
            + maze_rec["val_r2"]
            + maze_rec["probe_r2"]
        )
        cand = {
            "base_init_scale": float(scale),
            "rank": int(rank),
            "alpha": float(_LORA_SCALING * rank),
            "scaling": float(_LORA_SCALING),
            "trainable_param_count": param_count,
            "param_budget_ok": param_ok,
            "modular": mod_rec,
            "maze": maze_rec,
            "modular_stage1_pass": mod_pass,
            "maze_stage1_pass": maze_pass,
            "both_stage1_pass": both_pass,
            "composite_score": composite_score,
        }
        candidates.append(cand)
        print(
            f"  [Stage1 scale={scale:4.2f} r={rank:2d} params={param_count:5d}] "
            f"Mod(acc={mod_rec['val_acc']:.4f} F5={mod_rec['f_top5']:.4f} "
            f"pr={mod_rec['probe_acc']:.4f} t90={mod_rec['t90_step']} l2={mod_rec['final_lora_l2']:.2f}) | "
            f"Maze(R2={maze_rec['val_r2']:.4f} prR2={maze_rec['probe_r2']:.4f} l2={maze_rec['final_lora_l2']:.2f}) "
            f"-> both_pass={both_pass}"
        )

    # Mechanical selection: prefer minimum rank among candidates passing BOTH Modular & Maze;
    # tie-break by highest composite_score; if none pass both, pick highest composite_score
    # within the param budget.
    passing = [c for c in candidates if c["both_stage1_pass"]]
    if passing:
        selected = min(passing, key=lambda c: (int(c["rank"]), -float(c["composite_score"])))
        selection_reason = "min_rank_passing_both_modular_and_maze"
    else:
        eligible = [c for c in candidates if c["param_budget_ok"]] or candidates
        selected = max(eligible, key=lambda c: float(c["composite_score"]))
        selection_reason = "fallback_max_composite_score_none_passed_both"

    pos025_rec = res_map[pos_key]["record"]
    pos0_rec = res_map[f"s{pos_ablation_scale:g}_r{pos_ablation_rank}_modular"]["record"]
    pos_ablation = {
        "base_init_scale": float(pos_ablation_scale),
        "rank": int(pos_ablation_rank),
        "pos_scale_0_25": {
            "val_acc": float(pos025_rec["val_acc"]),
            "f_top5": float(pos025_rec["f_top5"]),
            "probe_acc": float(pos025_rec["probe_acc"]),
            "t90_step": pos025_rec["t90_step"],
            "min_post_t90_val_acc": pos025_rec["min_post_t90_val_acc"],
            "final_lora_l2": float(pos025_rec["final_lora_l2"]),
        },
        "pos_scale_0_0": {
            "val_acc": float(pos0_rec["val_acc"]),
            "f_top5": float(pos0_rec["f_top5"]),
            "probe_acc": float(pos0_rec["probe_acc"]),
            "t90_step": pos0_rec["t90_step"],
            "min_post_t90_val_acc": pos0_rec["min_post_t90_val_acc"],
            "final_lora_l2": float(pos0_rec["final_lora_l2"]),
        },
    }
    print(
        f"  [Stage1 pos_scale OFAT ({pos_ablation_scale}, r={pos_ablation_rank})] "
        f"pos=0.25 acc={pos025_rec['val_acc']:.4f} F5={pos025_rec['f_top5']:.4f} min_post={pos025_rec['min_post_t90_val_acc']} "
        f"| pos=0.0 acc={pos0_rec['val_acc']:.4f} F5={pos0_rec['f_top5']:.4f} min_post={pos0_rec['min_post_t90_val_acc']}"
    )
    print(
        f"[exp12_u3a2] Stage 1 mechanically selected: base_init_scale={selected['base_init_scale']}, "
        f"rank={selected['rank']}, alpha={selected['alpha']}, params={selected['trainable_param_count']} "
        f"({selection_reason})"
    )

    return {
        "seed": 0,
        "candidates": candidates,
        "pos_scale_ablation": pos_ablation,
        "selected_config": {
            "base_init_scale": float(selected["base_init_scale"]),
            "rank": int(selected["rank"]),
            "alpha": float(selected["alpha"]),
            "scaling": float(selected["scaling"]),
            "trainable_param_count": int(selected["trainable_param_count"]),
            "both_stage1_pass": bool(selected["both_stage1_pass"]),
            "composite_score": float(selected["composite_score"]),
            "selection_reason": selection_reason,
        },
    }


def _evaluate_stage2_subspace_and_wd(
    lora_cfg: FixedBasisLoRAConfig,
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
            seed=lora_cfg.rank * 17,
        )
        wd = ConditionalWeightDiffusion(cfg)
        train_res = wd.fit(w_all, graphs, layer_groups=layer_groups, runtime_config=runtime_cfg)
        w_rec = wd.reconstruct_weights(w_all)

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

    if ndg_wd is None:
        raise RuntimeError("Missing norm_decoupled_group WD instance.")

    pairs = ndg_wd.generate_reflow_pairs(
        graphs,
        n_pairs_per_graph=2 if quick else 4,
        seed=lora_cfg.rank * 29,
    )
    student, distill_res = ndg_wd.distill_reflow(
        pairs,
        epochs=20 if quick else 60,
        student_steps=4,
        seed=lora_cfg.rank * 31,
        runtime_config=runtime_cfg,
    )

    # Verify 0-grad, all-finite, and exact seed reproducibility for 4-step & 1-step Reflow.
    if student._net is None:
        raise RuntimeError("Student velocity network is unexpectedly None.")
    for p in student._net.parameters():
        p.grad = None

    t0 = time.perf_counter()
    teacher_sample = ndg_wd.sample_weights(graphs[0], seed=0, n_samples=4)
    teacher_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    student_sample_4a = student.sample_weights(graphs[0], seed=0, n_samples=4, steps=4)
    student_ms = (time.perf_counter() - t1) * 1000.0
    student_sample_4b = student.sample_weights(graphs[0], seed=0, n_samples=4, steps=4)

    student_sample_1a = student.sample_weights(graphs[0], seed=0, n_samples=2, steps=1)
    student_sample_1b = student.sample_weights(graphs[0], seed=0, n_samples=2, steps=1)

    zero_grad_verified = bool(all(p.grad is None for p in student._net.parameters()))
    repro_4_diff = float(np.max(np.abs(student_sample_4a - student_sample_4b)))
    repro_1_diff = float(np.max(np.abs(student_sample_1a - student_sample_1b)))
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
        "student_4step_all_finite": bool(np.all(np.isfinite(student_sample_4a))),
        "student_1step_all_finite": bool(np.all(np.isfinite(student_sample_1a))),
        "student_zero_grad_verified": zero_grad_verified,
        "student_4step_repro_max_abs_diff": repro_4_diff,
        "student_1step_repro_max_abs_diff": repro_1_diff,
    }

    return {
        "raw_lora_l2_by_universe": raw_means,
        "raw_cross_domain_l2_ratio": raw_l2_ratio,
        "norm_decoupled_dir_l2_by_universe": dir_means,
        "norm_decoupled_dir_l2_ratio": dir_l2_ratio,
        "subspace_comparison": wd_results,
        "reflow_smoke": reflow_smoke,
    }


def _aggregate_stage2_summary(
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
                    and r["init_lora_l2"] == 0.0
                    for r in recs
                )
            ),
        }
        if u in ("pendulum", "lorenz", "maze"):
            base["mean_val_r2"] = float(np.mean([r["val_r2"] for r in recs]))
            base["mean_probe_r2"] = float(np.mean([r["probe_r2"] for r in recs]))
            base["mean_random_val_r2"] = float(np.mean([r["random_val_r2"] for r in recs]))
            base["per_seed_val_r2"] = [float(r["val_r2"]) for r in recs]
            base["per_seed_probe_r2"] = [float(r["probe_r2"]) for r in recs]
        elif u == "modular":
            t90_vals = [r["t90_step"] for r in recs if r["t90_step"] is not None]
            post_vals = [
                r["min_post_t90_val_acc"]
                for r in recs
                if r["min_post_t90_val_acc"] is not None
            ]
            base["mean_val_acc"] = float(np.mean([r["val_acc"] for r in recs]))
            base["mean_peak_val_acc"] = float(np.mean([r["peak_val_acc"] for r in recs]))
            base["mean_probe_acc"] = float(np.mean([r["probe_acc"] for r in recs]))
            base["mean_f_top5"] = float(np.mean([r["f_top5"] for r in recs]))
            base["mean_random_val_acc"] = float(np.mean([r["random_val_acc"] for r in recs]))
            base["per_seed_val_acc"] = [float(r["val_acc"]) for r in recs]
            base["per_seed_f_top5"] = [float(r["f_top5"]) for r in recs]
            base["per_seed_probe_acc"] = [float(r["probe_acc"]) for r in recs]
            base["t90_per_seed"] = [r["t90_step"] for r in recs]
            base["mean_t90"] = float(np.mean(t90_vals)) if t90_vals else None
            base["min_post_t90_val_acc"] = float(min(post_vals)) if post_vals else None
        else:  # dyck
            base["mean_exact_match"] = float(np.mean([r["exact_match"] for r in recs]))
            base["mean_slot_acc"] = float(np.mean([r["slot_acc"] for r in recs]))
            base["mean_probe_exact_match"] = float(
                np.mean([r["probe_exact_match"] for r in recs])
            )
            base["mean_probe_slot_acc"] = float(np.mean([r["probe_slot_acc"] for r in recs]))
            base["mean_random_exact_match"] = float(
                np.mean([r["random_exact_match"] for r in recs])
            )
            base["mean_random_slot_acc"] = float(np.mean([r["random_slot_acc"] for r in recs]))
            base["per_seed_exact_match"] = [float(r["exact_match"]) for r in recs]
            base["per_seed_slot_acc"] = [float(r["slot_acc"]) for r in recs]
        agg[u] = base
    return agg


def _run_stage2_unified_verification(
    selected_scale: float,
    selected_rank: int,
    *,
    seeds: tuple[int, ...],
    quick: bool,
    workers: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    lora_cfg = _make_lora_config(selected_scale, selected_rank)
    ref_trunk = FixedBasisLoRATrunk(lora_cfg)
    canonical_fp = ref_trunk.backbone_fingerprint_sha256()
    trainable_params = int(ref_trunk.build_manifest().total_params)

    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for u in _UNIVERSE_ORDER:
            jobs.append(
                {
                    "job_key": f"stage2_s{seed}_{u}",
                    "universe": u,
                    "base_init_scale": selected_scale,
                    "rank": selected_rank,
                    "seed": seed,
                    "quick": quick,
                    "device": runtime_cfg.device,
                    "use_bf16": runtime_cfg.use_bf16,
                    "modular_pos_scale": 0.0,
                    "build_ghost": True,
                    "return_weights": True,
                    "num_threads": 1,
                }
            )

    print(
        f"[exp12_u3a2] Stage 2 unified 5-universe verification: "
        f"base_init_scale={selected_scale}, rank={selected_rank}, alpha={lora_cfg.alpha}, "
        f"params={trainable_params}, seeds={seeds} ({len(jobs)} trunks, workers={workers})"
    )
    res_map = _run_jobs(jobs, workers=workers, runtime=runtime)

    trained_items: list[
        tuple[str, int, LoRATrunkModel, UniverseSplits, GhostGraph, dict[str, Any]]
    ] = []
    records: list[dict[str, Any]] = []

    for seed in seeds:
        for u in _UNIVERSE_ORDER:
            key = f"stage2_s{seed}_{u}"
            res = res_map[key]
            rec = dict(res["record"])
            rec["matches_canonical_backbone_fp"] = bool(
                rec["backbone_fingerprint_sha256"] == canonical_fp
            )

            splits = _build_splits_for_universe(u, seed)
            model = _build_model_for_universe(
                u, splits, lora_cfg, seed=seed, modular_pos_scale=0.0
            )
            model = model.to(device=runtime.device)
            model.unpack_trunk_weights(res["packed_trunk_weights"])
            model.output_head.load_state_dict(res["head_state_dict"])
            model.eval()

            ghost_graph = res["ghost_graph"]
            if not isinstance(ghost_graph, GhostGraph):
                raise RuntimeError(f"Expected GhostGraph for {key}, got {type(ghost_graph)}.")

            trained_items.append((u, seed, model, splits, ghost_graph, rec))
            records.append(rec)
            print(
                f"  [Stage2 seed={seed} {u:8s}] "
                f"{rec['primary_metric_name']}={rec['primary_metric']:.4f} "
                f"lora_l2={rec['final_lora_l2']:.3f} eff_rank={rec['effective_rank']:.2f} "
                f"({rec['train_seconds']:.1f}s)"
            )

    agg = _aggregate_stage2_summary(records)
    sub_wd = _evaluate_stage2_subspace_and_wd(
        lora_cfg,
        trained_items,
        quick=quick,
        runtime=runtime,
        runtime_cfg=runtime_cfg,
    )

    all_frozen_exact = bool(
        all(
            r["matches_canonical_backbone_fp"]
            and r["adapter_frozen_max_abs_diff"] == 0.0
            and r["backbone_frozen_max_abs_diff"] == 0.0
            and r["init_lora_l2"] == 0.0
            for r in records
        )
    )

    return {
        "seeds": list(seeds),
        "lora_config": lora_cfg.to_dict(),
        "canonical_backbone_fingerprint_sha256": canonical_fp,
        "trainable_param_count": trainable_params,
        "n_layer_groups": len(ref_trunk.layer_group_slices()),
        "all_frozen_exact": all_frozen_exact,
        "runs": records,
        "universe_summary": agg,
        "subspace_and_wd": sub_wd,
    }


def _evaluate_preregistered_gates(
    stage2: dict[str, Any],
    ast_check: dict[str, Any],
) -> dict[str, Any]:
    agg = stage2["universe_summary"]
    sub = stage2["subspace_and_wd"]
    ndg = sub["subspace_comparison"]["norm_decoupled_group"]
    reflow = sub["reflow_smoke"]

    g1 = bool(
        ast_check["pass"]
        and int(stage2["trainable_param_count"]) <= _MAX_TRAINABLE_PARAMS
        and bool(stage2["all_frozen_exact"])
        and bool(reflow["teacher_all_finite"])
        and bool(reflow["student_4step_all_finite"])
        and bool(reflow["student_1step_all_finite"])
        and bool(reflow["student_zero_grad_verified"])
        and float(reflow["student_4step_repro_max_abs_diff"]) == 0.0
        and float(reflow["student_1step_repro_max_abs_diff"]) == 0.0
    )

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

    gates = {
        "U3A2-G1": "PASS" if g1 else "FAIL",
        "U3A2-G2": "PASS" if g2 else "FAIL",
        "U3A2-G3": "PASS" if g3 else "FAIL",
        "U3A2-G4": "PASS" if g4 else "FAIL",
        "U3A2-G5": "PASS" if g5 else "FAIL",
    }
    n_pass = sum(1 for v in gates.values() if v == "PASS")
    overall = "PASS" if n_pass == 5 else ("PARTIAL" if n_pass > 0 else "FAIL")
    return {
        "gates": gates,
        "n_passed": n_pass,
        "n_total": 5,
        "overall_status": overall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Ghost Phase U-3A.2 Targeted Resolution (Stage 1 + Stage 2)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp12_u3a2_resolution",
        help="Directory for summary.json output (never under artifacts/).",
    )
    parser.add_argument("--quick", action="store_true", help="Run fast <30s smoke mode.")
    parser.add_argument(
        "--device", type=str, default="auto", help="Device spec (auto/cpu/cuda/mps)."
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Enable bf16 autocast where supported."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel CPU workers (0 = auto: 1 in quick/GPU mode, up to 4 on CPU full mode).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if "artifacts" in out_dir.parts:
        raise ValueError("Refusing to write exp12_u3a2_resolution outputs inside artifacts/.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    runtime_cfg = RuntimePrecisionConfig(device=args.device, use_bf16=bool(args.bf16))
    runtime = resolve_runtime(runtime_cfg)

    if args.workers > 0:
        workers = int(args.workers)
    elif args.quick or runtime.device.type != "cpu":
        workers = 1
    else:
        workers = min(4, max(1, (os.cpu_count() or 1) // 2))

    stage2_seeds: tuple[int, ...] = (0,) if args.quick else (0, 1)

    print(
        f"[exp12_u3a2_resolution] mode={'quick' if args.quick else 'full'} "
        f"device={runtime.device} amp={runtime.amp_enabled} workers={workers} "
        f"stage2_seeds={stage2_seeds}"
    )

    ast_check = _run_ast_self_check()
    stage1 = _run_stage1_ablation(
        quick=args.quick,
        workers=workers,
        runtime=runtime,
        runtime_cfg=runtime_cfg,
    )
    sel = stage1["selected_config"]
    stage2 = _run_stage2_unified_verification(
        selected_scale=float(sel["base_init_scale"]),
        selected_rank=int(sel["rank"]),
        seeds=stage2_seeds,
        quick=args.quick,
        workers=workers,
        runtime=runtime,
        runtime_cfg=runtime_cfg,
    )
    gate_eval = _evaluate_preregistered_gates(stage2, ast_check)

    summary = {
        "experiment": "exp12_u3a2_resolution",
        "mode": "quick" if args.quick else "full",
        "elapsed_seconds": float(time.perf_counter() - t_total),
        "runtime": runtime.to_dict(),
        "workers": int(workers),
        "ast_self_check": ast_check,
        "stage1": stage1,
        "stage2": stage2,
        "gate_evaluation": gate_eval,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[exp12_u3a2_resolution] Done in {summary['elapsed_seconds']:.1f}s -> {summary_path}")
    print(
        f"=== Stage 2 (base_init_scale={sel['base_init_scale']}, rank={sel['rank']}, "
        f"alpha={sel['alpha']}, params={stage2['trainable_param_count']}, "
        f"frozen_exact={stage2['all_frozen_exact']}) ==="
    )
    for u in _UNIVERSE_ORDER:
        print(f"  {u:8s}: {json.dumps(stage2['universe_summary'][u], sort_keys=True)}")
    print(f"  subspace_and_wd: {json.dumps(stage2['subspace_and_wd'], sort_keys=True)}")
    print(
        f"[exp12_u3a2_resolution] Gates: {gate_eval['gates']} -> {gate_eval['overall_status']}"
    )


if __name__ == "__main__":
    main()
